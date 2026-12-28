# Git Cleanup Script - Remove unnecessary files before push

Write-Host "`n╔════════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║           CLEANING UP REPOSITORY FOR GIT PUSH                  ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

# 1. Remove temporary scripts
Write-Host "🗑️  Removing temporary scripts..." -ForegroundColor Yellow
$tempFiles = @(
    "evaluate_task7_fixed.py",
    "monitor_twitter.ps1",
    "wait_for_completion.ps1",
    "monitor_and_complete.ps1",
    "complete_to_100.ps1",
    "auto_train.ps1",
    "train_all_remaining.bat"
)

foreach ($file in $tempFiles) {
    if (Test-Path $file) {
        Remove-Item $file -Force
        Write-Host "   ✓ Deleted: $file" -ForegroundColor Green
    }
}

# 2. Remove duplicate documentation
Write-Host "`n📝 Removing duplicate documentation..." -ForegroundColor Yellow
$duplicateDocs = @(
    "PROJECT_COMPLETE.md",
    "PROJECT_STATUS.md",
    "IMPLEMENTATION_COMPLETE.md"
)

foreach ($file in $duplicateDocs) {
    if (Test-Path $file) {
        Remove-Item $file -Force
        Write-Host "   ✓ Deleted: $file" -ForegroundColor Green
    }
}

# 3. Clean up reports directory (keep only key reports)
Write-Host "`n📊 Cleaning reports directory..." -ForegroundColor Yellow
if (Test-Path "reports") {
    $keepReports = @(
        "COMPLETE_EVALUATION_REPORT.md",
        "evaluation_results_task7.json"
    )
    
    Get-ChildItem "reports" | Where-Object { 
        $_.Name -notin $keepReports 
    } | ForEach-Object {
        Remove-Item $_.FullName -Force
        Write-Host "   ✓ Deleted: reports/$($_.Name)" -ForegroundColor Green
    }
}

# 4. Summary
Write-Host "`n✅ Cleanup complete!" -ForegroundColor Green
Write-Host "`nFiles kept for git push:" -ForegroundColor Cyan
Write-Host "  ✓ Core code (data.py, model.py, train.py, etc.)" -ForegroundColor White
Write-Host "  ✓ Configuration (config.yaml, requirements.txt)" -ForegroundColor White
Write-Host "  ✓ Scripts (run.sh, run_*.bat)" -ForegroundColor White
Write-Host "  ✓ Documentation (README.md, TRAINING_GUIDE.md, QUICK_START.md, PROJECT_FINAL_SUMMARY.md)" -ForegroundColor White
Write-Host "  ✓ Key reports (COMPLETE_EVALUATION_REPORT.md, evaluation_results_task7.json)" -ForegroundColor White
Write-Host "  ✓ Training results (outputs/results_*.json)" -ForegroundColor White

Write-Host "`nFiles excluded (in .gitignore):" -ForegroundColor Cyan
Write-Host "  ❌ Model files (*.pt, *.pth) - 36.61 GB" -ForegroundColor Red
Write-Host "  ❌ Datasets directory" -ForegroundColor Red
Write-Host "  ❌ Python cache (__pycache__/)" -ForegroundColor Red

Write-Host "`n📦 Repository is now clean and ready for git push!" -ForegroundColor Green
Write-Host "   Estimated size: < 1 MB`n" -ForegroundColor White
