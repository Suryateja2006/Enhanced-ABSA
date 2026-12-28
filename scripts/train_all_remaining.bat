@echo off
REM Batch script to train all remaining datasets for Section 35 compliance
REM Run this after laptop_4way completes

echo ================================================================
echo Enhanced TD-BERT - Full Training (Section 35)
echo ================================================================
echo.
echo This script will train the remaining 3 datasets:
echo   - Restaurant 3-way
echo   - Restaurant 4-way
echo   - Twitter 3-way
echo.
echo Note: Laptop 4-way should already be running in a separate terminal
echo.
echo Each training run takes approximately:
echo   - GPU: 15-30 minutes
echo   - CPU: 2-4 hours
echo.
pause

echo.
echo ================================================================
echo [3/5] Training Restaurant 3-way
echo ================================================================
cd /d "%~dp0"
call run_train.bat --dataset restaurant_3way --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
if errorlevel 1 (
    echo ERROR: Restaurant 3-way training failed!
    pause
    exit /b 1
)
echo Restaurant 3-way complete!
echo.

echo ================================================================
echo [4/5] Training Restaurant 4-way
echo ================================================================
cd /d "%~dp0"
call run_train.bat --dataset restaurant_4way --num_classes 4 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
if errorlevel 1 (
    echo ERROR: Restaurant 4-way training failed!
    pause
    exit /b 1
)
echo Restaurant 4-way complete!
echo.

echo ================================================================
echo [5/5] Training Twitter 3-way
echo ================================================================
cd /d "%~dp0"
call run_train.bat --dataset tweet --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
if errorlevel 1 (
    echo ERROR: Twitter training failed!
    pause
    exit /b 1
)
echo Twitter 3-way complete!
echo.

echo ================================================================
echo All Training Complete!
echo ================================================================
echo.
echo Checkpoints saved to:
echo   - outputs/models/restaurant_3way/
echo   - outputs/models/restaurant_4way/
echo   - outputs/models/twitter_3way/
echo.
echo Results saved to:
echo   - outputs/results_restaurant_3way.json
echo   - outputs/results_restaurant_4way.json
echo   - outputs/results_tweet.json
echo.
echo Next steps:
echo   1. Verify all checkpoints exist
echo   2. Review results files
echo   3. Run Task 7 evaluation (hard-data, neutral-only, single vs multi)
echo   4. Create consolidated results report
echo.
pause
