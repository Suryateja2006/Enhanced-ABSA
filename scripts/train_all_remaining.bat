@echo off
setlocal

REM Train the three domain-specific models in sequence.
for %%D in (restaurant_3way restaurant_4way tweet) do (
    call "%~dp0run_train.bat" --dataset %%D --batch_size 16 --num_epochs 6 --learning_rate 2e-5
    if errorlevel 1 exit /b 1
)
