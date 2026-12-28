# Auto-continue training script
# Monitors restaurant_3way and starts remaining datasets automatically

Write-Host "=== Auto-Training Monitor ===" -ForegroundColor Cyan
Write-Host "Waiting for restaurant_3way to complete..."

# Wait for restaurant_3way to complete
while (-not (Test-Path "outputs/best_model/restaurant_3way/best_model.pt")) {
    Write-Host "." -NoNewline
    Start-Sleep -Seconds 30
}

Write-Host "`n✓ Restaurant 3-way completed!" -ForegroundColor Green
Write-Host ""

# Display results
if (Test-Path "outputs/results_restaurant_3way.json") {
    $results = Get-Content "outputs/results_restaurant_3way.json" | ConvertFrom-Json
    Write-Host "Results:"
    Write-Host "  Accuracy: $($results.test_metrics.accuracy * 100)%"
    Write-Host "  Macro-F1: $($results.test_metrics.macro_f1 * 100)%"
}

Write-Host "`nStarting restaurant_4way..." -ForegroundColor Yellow
& cmd /c run_train.bat --dataset restaurant_4way --num_classes 4 --batch_size 16 --num_epochs 6 --learning_rate 2e-5

# Wait for restaurant_4way
Write-Host "`nWaiting for restaurant_4way to complete..."
while (-not (Test-Path "outputs/best_model/restaurant_4way/best_model.pt")) {
    Write-Host "." -NoNewline
    Start-Sleep -Seconds 30
}

Write-Host "`n✓ Restaurant 4-way completed!" -ForegroundColor Green

# Display results
if (Test-Path "outputs/results_restaurant_4way.json") {
    $results = Get-Content "outputs/results_restaurant_4way.json" | ConvertFrom-Json
    Write-Host "Results:"
    Write-Host "  Accuracy: $($results.test_metrics.accuracy * 100)%"
    Write-Host "  Macro-F1: $($results.test_metrics.macro_f1 * 100)%"
}

Write-Host "`nStarting twitter (final dataset)..." -ForegroundColor Yellow
& cmd /c run_train.bat --dataset tweet --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5

# Wait for tweet
Write-Host "`nWaiting for twitter to complete..."
while (-not (Test-Path "outputs/best_model/twitter_3way/best_model.pt")) {
    Write-Host "." -NoNewline
    Start-Sleep -Seconds 30
}

Write-Host "`n✓ Twitter completed!" -ForegroundColor Green

# Display results
if (Test-Path "outputs/results_tweet.json") {
    $results = Get-Content "outputs/results_tweet.json" | ConvertFrom-Json
    Write-Host "Results:"
    Write-Host "  Accuracy: $($results.test_metrics.accuracy * 100)%"
    Write-Host "  Macro-F1: $($results.test_metrics.macro_f1 * 100)%"
}

Write-Host "`n=== ALL TRAINING COMPLETE ===" -ForegroundColor Green
Write-Host "All 5 datasets trained successfully!"
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Review all results: ls outputs/results_*.json"
Write-Host "  2. Test inference: python predict.py --checkpoint outputs/best_model/laptop_3way/best_model.pt"
Write-Host "  3. Launch website with python run.py web"
Write-Host "  4. Run Task 7 evaluation"
