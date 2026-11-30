@echo off
rem Lance le Labo Desk accessible depuis ton telephone (meme Wi-Fi).
rem L'adresse a ouvrir sur le telephone s'affiche ci-dessous.
cd /d "%~dp0.."
title Labo Desk (telephone)
set LABO_DESK_LAN=1
uv run --extra openbb labo-desk
pause
