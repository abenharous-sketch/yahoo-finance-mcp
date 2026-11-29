@echo off
rem Lance le Labo Desk (http://127.0.0.1:8800) et ouvre le navigateur.
rem Double-clic depuis l'Explorateur, ou copie un raccourci sur le Bureau.
cd /d "%~dp0.."
title Labo Desk
uv run --extra openbb labo-desk
pause
