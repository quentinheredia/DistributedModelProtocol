use std::{
    io,
    path::PathBuf,
    process::{ExitStatus, Stdio},
    time::Duration,
};

use dmp_core::proto::LayerLocationTable;
use tokio::{
    process::{Child, Command},
    sync::watch,
    time::timeout,
};

use super::{ContextOptions, split_flags};
use crate::AdapterError;

/// Runs `llama-server` with the layer placement that DMP computed.
pub struct LlamaServer {
    pub program: PathBuf,
    pub model: PathBuf,
    /// Must be the options that the tables were planned with.
    pub context: ContextOptions,
    /// Passed on after DMP's own options, so they can override them.
    pub extra_args: Vec<String>,
    /// How long a table must stay unchanged before it is used. Workers tend to arrive
    /// together, and each restart loads the whole model again.
    pub settle_time: Duration,
    pub restart_delay: Duration,
}

#[derive(Debug)]
pub enum LlamaServerEvent {
    /// Started with these options for this table version.
    Started(u64, Vec<String>),
    /// Stopped because the table changed. Requests in progress are lost.
    Replaced,
    Exited(ExitStatus),
    Failed(AdapterError),
}

impl LlamaServer {
    /// Keeps the server running for the latest table, and stopped while there is none.
    /// Returns once `tables` is closed.
    pub async fn run(
        &self,
        mut tables: watch::Receiver<Option<LayerLocationTable>>,
        mut on_event: impl FnMut(LlamaServerEvent),
    ) {
        loop {
            let latest = tables.borrow_and_update().clone();
            let Some(table) = latest else {
                if tables.changed().await.is_err() {
                    return;
                }
                continue;
            };
            match timeout(self.settle_time, tables.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) => return,
                Err(_unchanged) => {}
            }

            let flags = [split_flags(&table), self.context.flags()].concat();
            match self.spawn(&flags) {
                Ok(mut child) => {
                    on_event(LlamaServerEvent::Started(table.llt_version, flags));
                    tokio::select! {
                        changed = tables.changed() => {
                            let _ = child.kill().await;
                            if changed.is_err() {
                                return;
                            }
                            on_event(LlamaServerEvent::Replaced);
                            continue;
                        }
                        status = child.wait() => on_event(match status {
                            Ok(status) => LlamaServerEvent::Exited(status),
                            Err(error) => LlamaServerEvent::Failed(error.into()),
                        }),
                    }
                }
                Err(error) => on_event(LlamaServerEvent::Failed(error)),
            }
            // A new table may be on its way, for example because a Worker just died.
            if let Ok(Err(_)) = timeout(self.restart_delay, tables.changed()).await {
                return;
            }
        }
    }

    fn spawn(&self, flags: &[String]) -> Result<Child, AdapterError> {
        Command::new(&self.program)
            .arg("--model")
            .arg(&self.model)
            .args(flags)
            .args(&self.extra_args)
            .stdin(Stdio::null())
            // Standard output is reserved for layer tables.
            .stdout(io::stderr())
            .kill_on_drop(true)
            .spawn()
            .map_err(|source| AdapterError::Spawn {
                program: self.program.clone(),
                source,
            })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use dmp_core::proto::LayerAssignment;
    use tokio::sync::mpsc;

    use super::*;

    /// Generous, so that a busy CI machine does not cause false failures.
    const TEST_TIMEOUT: Duration = Duration::from_secs(10);

    struct Harness {
        tables: watch::Sender<Option<LayerLocationTable>>,
        events: mpsc::UnboundedReceiver<LlamaServerEvent>,
    }

    impl Harness {
        fn start(script: &str) -> Self {
            let server = LlamaServer {
                program: format!("{}/tests/{script}", env!("CARGO_MANIFEST_DIR")).into(),
                model: "model.gguf".into(),
                context: ContextOptions::default(),
                extra_args: Vec::new(),
                settle_time: Duration::from_millis(100),
                restart_delay: Duration::from_millis(10),
            };
            let (tables, receiver) = watch::channel(None);
            let (sender, events) = mpsc::unbounded_channel();
            tokio::spawn(async move {
                server
                    .run(receiver, |event| {
                        let _ = sender.send(event);
                    })
                    .await;
            });
            Self { tables, events }
        }

        fn publish(&self, llt_version: u64) {
            let pipeline = vec![LayerAssignment {
                start_layer: 1,
                end_layer: 4,
                tensor_endpoint: "10.0.0.1:9001".into(),
                ..Default::default()
            }];
            self.tables
                .send(Some(LayerLocationTable {
                    llt_version,
                    pipeline,
                    ..Default::default()
                }))
                .unwrap();
        }

        async fn next(&mut self) -> LlamaServerEvent {
            timeout(TEST_TIMEOUT, self.events.recv())
                .await
                .unwrap()
                .unwrap()
        }
    }

    #[tokio::test]
    async fn a_new_table_replaces_the_running_server() {
        let mut harness = Harness::start("fake-server.sh");
        harness.publish(1);
        assert!(matches!(
            harness.next().await,
            LlamaServerEvent::Started(1, _)
        ));
        harness.publish(2);
        assert!(matches!(harness.next().await, LlamaServerEvent::Replaced));
        assert!(matches!(
            harness.next().await,
            LlamaServerEvent::Started(2, _)
        ));
    }

    #[tokio::test]
    async fn tables_in_quick_succession_start_the_server_once() {
        let mut harness = Harness::start("fake-server.sh");
        for version in 1..=3 {
            harness.publish(version);
        }
        assert!(matches!(
            harness.next().await,
            LlamaServerEvent::Started(3, _)
        ));
    }

    #[tokio::test]
    async fn the_server_stops_while_there_is_no_table() {
        let mut harness = Harness::start("fake-server.sh");
        harness.publish(1);
        harness.next().await;
        harness.tables.send(None).unwrap();
        assert!(matches!(harness.next().await, LlamaServerEvent::Replaced));
        let quiet = timeout(Duration::from_millis(300), harness.events.recv()).await;
        assert!(quiet.is_err(), "{quiet:?}");
    }

    #[tokio::test]
    async fn a_crashed_server_is_started_again() {
        let mut harness = Harness::start("fake-crash.sh");
        harness.publish(1);
        for _ in 0..2 {
            assert!(matches!(
                harness.next().await,
                LlamaServerEvent::Started(1, _)
            ));
            assert!(matches!(harness.next().await, LlamaServerEvent::Exited(_)));
        }
    }
}
