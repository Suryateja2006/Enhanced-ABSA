# Twitter Training Monitor
# Tracks progress and displays completion status

$startTime = Get-Date
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Cyan
Write-Host " MONITORING TWITTER TRAINING " -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Cyan
Write-Host ""
Write-Host "Started: $($startTime.ToString('HH:mm:ss'))"
Write-Host "Expected: 15-30 minutes (GPU) or 2-4 hours (CPU)"
Write-Host ""

$checkpointPath = "outputs/best_model/twitter_3way/best_model.pt"
$resultsPath = "outputs/results_tweet.json"

Write-Host "Waiting for training to complete..."
Write-Host "(This will check every 30 seconds)"
Write-Host ""

$lastCheck = Get-Date
$checkCount = 0

while (-not (Test-Path $checkpointPath)) {
    $elapsed = [math]::Round(((Get-Date) - $startTime).TotalMinutes, 1)
    $checkCount++
    
    # Check every 30 seconds
    if (((Get-Date) - $lastCheck).TotalSeconds -ge 30) {
        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Check #$checkCount - Elapsed: $elapsed min" -ForegroundColor Gray
        
        # Check if process is still running
        $pythonProcs = Get-Process python* -ErrorAction SilentlyContinue
        if (-not $pythonProcs) {
            Write-Host ""
            Write-Host "⚠ Warning: No Python process detected!" -ForegroundColor Yellow
            Write-Host "Training may have failed. Check for errors:" -ForegroundColor Yellow
            Write-Host "  - Review console output if visible"
            Write-Host "  - Check if directory exists: outputs/best_model/twitter_3way/"
            Write-Host "  - Restart with: run_train.bat --dataset tweet --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5"
            exit 1
        }
        
        $lastCheck = Get-Date
    }
    
    Start-Sleep -Seconds 5
}

$endTime = Get-Date
$totalTime = [math]::Round(($endTime - $startTime).TotalMinutes, 1)

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Green
Write-Host " TWITTER TRAINING COMPLETE! " -ForegroundColor Green -BackgroundColor Black
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Green
Write-Host ""
Write-Host "Completed: $($endTime.ToString('HH:mm:ss'))"
Write-Host "Total time: $totalTime minutes"
Write-Host ""

# Load and display results
if (Test-Path $resultsPath) {
    Start-Sleep -Seconds 2  # Wait for file to be fully written
    $results = Get-Content $resultsPath | ConvertFrom-Json
    $acc = [math]::Round($results.test_metrics.accuracy * 100, 2)
    $f1 = [math]::Round($results.test_metrics.macro_f1 * 100, 2)
    $loss = [math]::Round($results.test_metrics.loss, 4)
    
    Write-Host "Twitter Results:" -ForegroundColor Cyan
    Write-Host "  Accuracy: $acc%" -ForegroundColor White
    Write-Host "  Macro-F1: $f1%" -ForegroundColor White
    Write-Host "  Loss: $loss" -ForegroundColor White
    Write-Host ""
}

Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Green
Write-Host " ALL 5 DATASETS COMPLETE! " -ForegroundColor Green -BackgroundColor Black
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Green
Write-Host ""

# Show all results
Write-Host "Complete Results Summary:" -ForegroundColor Cyan
Write-Host ""
Write-Host "Dataset                 Accuracy    Macro-F1"
Write-Host "───────────────────────────────────────────────"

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
    $ds = $r.Dataset.PadRight(23)
    $acc = "$($r.Acc)%".PadLeft(7)
    $f1 = "$($r.F1)%".PadLeft(7)
    Write-Host "$ds $acc     $f1"
}

Write-Host ""
$avgAcc = ($allResults | Measure-Object -Property Acc -Average).Average
$avgF1 = ($allResults | Measure-Object -Property F1 -Average).Average
Write-Host "Average:                $([math]::Round($avgAcc,2))%      $([math]::Round($avgF1,2))%" -ForegroundColor Yellow
Write-Host ""

Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Cyan
Write-Host " PROJECT 100% COMPLETE! " -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Cyan
Write-Host ""

Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "  1. Review all results: Get-ChildItem outputs/results_*.json"
Write-Host "  2. Test inference: python predict.py --checkpoint outputs/best_model/twitter_3way/best_model.pt"
Write-Host "  3. Run evaluation: python evaluate_task7.py"
Write-Host "  4. Launch website with python run.py web"
Write-Host "  5. Generate final report: python generate_final_report.py"
Write-Host ""
