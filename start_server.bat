@echo off
echo Starting Land Cover Segmentation Server...
echo.
python -m uvicorn main:app --host 0.0.0.0 --port 8000
pause
