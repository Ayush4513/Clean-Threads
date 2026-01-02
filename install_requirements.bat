@echo off
echo Installing dependencies with pre-built wheels...
echo.
echo This will install packages using pre-built wheels to avoid compilation.
echo.

pip install --upgrade pip
pip install --only-binary :all: scikit-learn pandas flask numpy joblib

echo.
echo Installation complete!
pause

