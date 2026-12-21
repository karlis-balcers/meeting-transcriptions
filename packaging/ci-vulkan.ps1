# Build dependency for Windows CI only. Users get the loader from their GPU driver.
$ErrorActionPreference = 'Stop'
$version = '1.4.350.0'
$sha256 = '855b27ba05d2d8119c5114c5d4ff870ca38f2c632b11e1bb9923b9b7e6ecfe7b'
$installer = Join-Path $env:RUNNER_TEMP 'vulkan-sdk.exe'
$sdk = Join-Path $env:RUNNER_TEMP 'VulkanSDK'
$url = "https://sdk.lunarg.com/sdk/download/$version/windows/vulkansdk-windows-X64-$version.exe"
Invoke-WebRequest -Uri $url -OutFile $installer -MaximumRetryCount 3
if ((Get-FileHash $installer -Algorithm SHA256).Hash -ne $sha256) {
    throw 'Vulkan SDK checksum mismatch'
}
$options = "--root `"$sdk`" --accept-licenses --default-answer --confirm-command install"
$setup = Start-Process $installer -ArgumentList $options -Wait -PassThru
if ($setup.ExitCode -or !(Test-Path "$sdk\Bin\glslc.exe")) {
    throw 'Vulkan SDK installation failed'
}
Add-Content $env:GITHUB_ENV "VULKAN_SDK=$sdk"
Add-Content $env:GITHUB_PATH "$sdk\Bin"
