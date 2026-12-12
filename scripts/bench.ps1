# bench.ps1 — CPU vs GPU across grid sizes and charge counts -> CSV
# Run from the repo root in "x64 Native Tools / Developer PowerShell for VS":
#   .\scripts\bench.ps1
# (On Linux / the cloud T4, use scripts/bench.sh instead.)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path out, results | Out-Null

$csv = "results\bench_$env:COMPUTERNAME.csv"
"device,N,charges,cpu_ms,gpu_kernel_ms,gpu_total_ms,speedup_kernel,max_rel_err" | Out-File $csv -Encoding ascii

foreach ($k in 2, 64, 512) {
    foreach ($n in 256, 512, 1024, 2048) {
        # The CPU reference gets slow at (2048, 512): ~2 billion interactions.
        $args_ = @("$n", "--random", "$k", "--bench")
        Write-Host "N=$n charges=$k ..."
        $line = & .\field.exe @args_
        if ($LASTEXITCODE -ne 0) { throw "field.exe failed (exit $LASTEXITCODE) at N=$n K=$k" }
        $line | Out-File $csv -Append -Encoding ascii
        Write-Host "   $line"
    }
}
Write-Host "`nSaved $csv"
