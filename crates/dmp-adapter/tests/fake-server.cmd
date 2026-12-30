@echo off
rem Stands in for a server that runs until it is stopped. It loops by itself, because
rem a program started from here would outlive it.
:wait
goto wait
