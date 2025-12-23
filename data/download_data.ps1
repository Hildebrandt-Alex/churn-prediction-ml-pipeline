# PowerShell script to download Telco Customer Churn dataset

Write-Host "======================================" -ForegroundColor Cyan
Write-Host "Telco Churn Dataset Download Script" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# Target directory
$TargetDir = "data\sample"
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

# Dataset URL
$DatasetUrl = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
$OutputFile = "$TargetDir\telco_churn.csv"

Write-Host "Downloading dataset from: $DatasetUrl" -ForegroundColor Yellow
Write-Host "Target file: $OutputFile" -ForegroundColor Yellow
Write-Host ""

try {
    # Download using Invoke-WebRequest
    Invoke-WebRequest -Uri $DatasetUrl -OutFile $OutputFile -UseBasicParsing
    
    Write-Host ""
    Write-Host "✅ Download successful!" -ForegroundColor Green
    Write-Host "File saved to: $OutputFile" -ForegroundColor Green
    Write-Host ""
    
    # Show file info
    $FileInfo = Get-Item $OutputFile
    $Lines = (Get-Content $OutputFile | Measure-Object -Line).Lines
    
    Write-Host "Number of lines: $Lines" -ForegroundColor Cyan
    Write-Host "File size: $([math]::Round($FileInfo.Length / 1KB, 2)) KB" -ForegroundColor Cyan
    Write-Host ""
    
    Write-Host "You can now train a model using:" -ForegroundColor Yellow
    Write-Host "  python src/training.py --data $OutputFile --output media/models/churn_model.joblib" -ForegroundColor White
    
} catch {
    Write-Host ""
    Write-Host "❌ Download failed!" -ForegroundColor Red
    Write-Host "Error: $_" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please download the dataset manually from:" -ForegroundColor Yellow
    Write-Host "https://www.kaggle.com/datasets/blastchar/telco-customer-churn" -ForegroundColor White
    Write-Host ""
    Write-Host "Save it as: $OutputFile" -ForegroundColor Yellow
    exit 1
}

Write-Host ""
Write-Host "======================================" -ForegroundColor Cyan
