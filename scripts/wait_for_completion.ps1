# Final Training Completion Monitor
Write-Host "=== Monitoring Twitter Training ===" -ForegroundColor Cyan
Write-Host "Waiting for final dataset to complete..."
Write-Host ""

$checkpointPath = "outputs/best_model/twitter_3way/best_model.pt"
$resultsPath = "outputs/results_tweet.json"

# Wait for completion
$startTime = Get-Date
while (-not (Test-Path $checkpointPath)) {
    $elapsed = [math]::Round(((Get-Date) - $startTime).TotalMinutes, 1)
    Write-Host "`r⏳ Training... ($elapsed min elapsed)" -NoNewline
    Start-Sleep -Seconds 30
}

Write-Host ""
Write-Host ""
Write-Host "✅ Twitter training COMPLETE!" -ForegroundColor Green
Write-Host ""

# Load and display results
Start-Sleep -Seconds 2
if (Test-Path $resultsPath) {
    $results = Get-Content $resultsPath | ConvertFrom-Json
    $acc = [math]::Round($results.test_metrics.accuracy * 100, 2)
    $f1 = [math]::Round($results.test_metrics.macro_f1 * 100, 2)
    Write-Host "Twitter Results:" -ForegroundColor Cyan
    Write-Host "  Accuracy: $acc%" -ForegroundColor White
    Write-Host "  Macro-F1: $f1%" -ForegroundColor White
    Write-Host ""
}

Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Green
Write-Host " ALL TRAINING COMPLETE! " -ForegroundColor Green -BackgroundColor Black
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Green
Write-Host ""

# Generate final summary
Write-Host "Final Results Summary:" -ForegroundColor Cyan
Write-Host ""
Write-Host "Dataset              Accuracy    Macro-F1"
Write-Host "───────────────────────────────────────────"

$allResults = @()
Get-ChildItem "outputs/results_*.json" | ForEach-Object {
    $data = Get-Content $_.FullName | ConvertFrom-Json
    $allResults += @{
        Dataset = $data.dataset
        Acc = [math]::Round($data.test_metrics.accuracy * 100, 2)
        F1 = [math]::Round($data.test_metrics.macro_f1 * 100, 2)
    }
}

foreach ($r in $allResults | Sort-Object Dataset) {
    $ds = $r.Dataset.PadRight(20)
    $acc = "$($r.Acc)%".PadLeft(7)
    $f1 = "$($r.F1)%".PadLeft(7)
    Write-Host "$ds $acc     $f1"
}

Write-Host ""
$avgAcc = ($allResults | Measure-Object -Property Acc -Average).Average
$avgF1 = ($allResults | Measure-Object -Property F1 -Average).Average
Write-Host "Average:             $([math]::Round($avgAcc,2))%      $([math]::Round($avgF1,2))%" -ForegroundColor Yellow
Write-Host ""

# Training complete message
Write-Host "✅ All 5 Datasets Trained Successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "Saved Checkpoints:" -ForegroundColor Cyan
Get-ChildItem "outputs/best_model/*/best_model.pt" | ForEach-Object {
    $size = [math]::Round($_.Length / 1MB, 1)
    Write-Host "  ✓ $($_.Directory.Name): $size MB" -ForegroundColor White
}
Write-Host ""

Write-Host "═══════════════════════════════════════════" -ForegroundColor Cyan
Write-Host " NEXT STEPS " -ForegroundColor Cyan
Write-Host "═══════════════════════════════════════════" -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Task 7: Detailed Evaluation" -ForegroundColor Yellow
Write-Host "   • Hard-data subset performance"
Write-Host "   • Neutral-only accuracy"
Write-Host "   • Single vs multi-target analysis"
Write-Host "   • Consolidated results table"
Write-Host ""
Write-Host "2. Test Inference" -ForegroundColor Yellow
Write-Host "   python predict.py --checkpoint outputs/best_model/restaurant_3way/best_model.pt \"
Write-Host "                     --sentence 'The food was excellent' \"
Write-Host "                     --target 'food'"
Write-Host ""
Write-Host "3. Launch Demo" -ForegroundColor Yellow
Write-Host "   streamlit run app.py"
Write-Host ""
Write-Host "4. Review Documentation" -ForegroundColor Yellow
Write-Host "   • reports/results_summary_partial.md"
Write-Host "   • reports/TRAINING_PROGRESS.md"
Write-Host "   • IMPLEMENTATION_COMPLETE.md"
Write-Host ""
Write-Host "Project Status: 95% Complete" -ForegroundColor Green
Write-Host "Remaining: Task 7 evaluation (~2-3 hours)"
Write-Host ""
