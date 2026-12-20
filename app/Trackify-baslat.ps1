$root = $PSScriptRoot
$htmlPath = Join-Path $root 'Trackify.html'
if (-not (Test-Path $htmlPath)) {
  Write-Host 'Trackify.html tapilmadi. Bu faylin yaninda Trackify.html olmalidir.'
  Read-Host 'Cixmaq ucun Enter basin'
  exit
}
$url = 'http://localhost:8000/Trackify.html'
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add('http://localhost:8000/')
try { $listener.Start() } catch {
  Write-Host 'Server baslamadi. Ola bilsin ki, Trackify artiq acigdir (port 8000 doludur).'
  Read-Host 'Cixmaq ucun Enter basin'
  exit
}
try { Start-Process chrome $url } catch { Start-Process $url }
Write-Host 'Trackify isleyir: http://localhost:8000/Trackify.html'
Write-Host 'Dayandirmaq ucun bu pencereni baglayin.'
while ($listener.IsListening) {
  $ctx = $listener.GetContext()
  $p = $ctx.Request.Url.LocalPath.TrimStart('/')
  if ($p -eq '' -or $p -eq 'Trackify.html') {
    $bytes = [IO.File]::ReadAllBytes($htmlPath)
    $ctx.Response.ContentType = 'text/html; charset=utf-8'
    $ctx.Response.OutputStream.Write($bytes, 0, $bytes.Length)
  } else {
    $ctx.Response.StatusCode = 404
  }
  $ctx.Response.OutputStream.Close()
}
