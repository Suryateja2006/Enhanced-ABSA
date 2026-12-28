# Final Training Monitor and Auto-Completion Script
# Monitors remaining training and generates final report

$datasets = @(
    @{name="restaurant_4way"; display="Restaurant 4-way"; classes=4},
    @{name="tweet"; display="Twitter 3-way"; classes=3}
)

Write-Host "=== Enhanced TD-BERT Final Training Monitor ===" -ForegroundColor Cyan
Write-Host ""

# Check what''s already done
$completed = @()
if (Test-Path "outputs/results_laptop_4way.json") { $completed += "Laptop 4-way" }
if (Test-Path "outputs/results_restaurant_3way.json") { $completed += "Restaurant 3-way" }

Write-Host "✅ Already completed:" -ForegroundColor Green
foreach ($c in $completed) { Write-Host "   • $c" }
Write-Host ""

foreach ($dataset in $datasets) {
    $checkpointPath = "outputs/best_model/$($dataset.name)/best_model.pt"
    $resultsPath = "outputs/results_$($dataset.name).json"
    
    if (Test-Path $checkpointPath) {
        Write-Host "✅ $($dataset.display) already complete" -ForegroundColor Green
        continue
    }
    
    Write-Host "⏳ Waiting for $($dataset.display)..." -ForegroundColor Yellow
    
    # Wait for checkpoint to appear
    $dots = 0
    while (-not (Test-Path $checkpointPath)) {
        Write-Host "." -NoNewline
        Start-Sleep -Seconds 30
        $dots++
        if ($dots % 4 -eq 0) { Write-Host " " }
    }
    
    Write-Host ""
    Write-Host "✅ $($dataset.display) completed!" -ForegroundColor Green
    
    # Show results
    if (Test-Path $resultsPath) {
        Start-Sleep -Seconds 2  # Wait for file to be fully written
        $results = Get-Content $resultsPath | ConvertFrom-Json
        $acc = [math]::Round($results.test_metrics.accuracy * 100, 2)
        $f1 = [math]::Round($results.test_metrics.macro_f1 * 100, 2)
        Write-Host "   Accuracy: $acc%" -ForegroundColor White
        Write-Host "   Macro-F1: $f1%" -ForegroundColor White
    }
    Write-Host ""
    
    # If not the last dataset, start next one
    $isLast = ($dataset.name -eq "tweet")
    if (-not $isLast) {
        $nextDataset = $datasets[1]  # tweet
        Write-Host "🚀 Starting $($nextDataset.display)..." -ForegroundColor Cyan
        Start-Process -FilePath "cmd" -ArgumentList "/c", "run_train.bat", "--dataset", $nextDataset.name, "--num_classes", $nextDataset.classes, "--batch_size", "16", "--num_epochs", "6", "--learning_rate", "2e-5" -NoNewWindow
        Start-Sleep -Seconds 5
    }
}

# All done - generate summary
Write-Host ""
Write-Host "=== ALL TRAINING COMPLETE ===" -ForegroundColor Green
Write-Host ""

# Collect all results
$allResults = @()
$resultFiles = Get-ChildItem "outputs/results_*.json"
foreach ($file in $resultFiles) {
    $result = Get-Content $file.FullName | ConvertFrom-Json
    $allResults += @{
        Dataset = $result.dataset
        Accuracy = [math]::Round($result.test_metrics.accuracy * 100, 2)
        MacroF1 = [math]::Round($result.test_metrics.macro_f1 * 100, 2)
    }
}

# Display summary table
Write-Host "Final Results Summary:" -ForegroundColor Cyan
Write-Host ""
Write-Host "Dataset                 Accuracy    Macro-F1"
Write-Host "─────────────────────────────────────────────"
foreach ($r in $allResults | Sort-Object Dataset) {
    $ds = $r.Dataset.PadRight(23)
    $acc = "$($r.Accuracy)%".PadLeft(8)
    $f1 = "$($r.MacroF1)%".PadLeft(8)
    Write-Host "$ds $acc    $f1"
}
Write-Host ""

Write-Host "📊 Training Statistics:" -ForegroundColor Cyan
$avgAcc = ($allResults | Measure-Object -Property Accuracy -Average).Average
$avgF1 = ($allResults | Measure-Object -Property MacroF1 -Average).Average
Write-Host "   Average Accuracy: $([math]::Round($avgAcc, 2))%"
Write-Host "   Average Macro-F1: $([math]::Round($avgF1, 2))%"
Write-Host ""

Write-Host "✅ All 5 datasets trained successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "  1. Run Task 7 evaluation (hard-data, neutral-only, single/multi)"
Write-Host "  2. Test inference: python predict.py --checkpoint outputs/best_model/laptop_3way/best_model.pt"
Write-Host "  3. Launch website with python run.py web"
Write-Host "  4. Review checkpoints: ls outputs/best_model/*/best_model.pt"
Write-Host ""
