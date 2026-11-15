# Sintetiza uma frase em WAV usando as vozes locais do Windows (OneCore/WinRT).
# Uso: powershell -File sintetizar_fala.ps1 -Texto "..." -Voz "Daniel" -Saida "x.wav"
# Usado apenas para gerar áudio FICTÍCIO de cenários simulados de consulta.
param(
    [Parameter(Mandatory = $true)][string]$Texto,
    [Parameter(Mandatory = $true)][string]$Voz,
    [Parameter(Mandatory = $true)][string]$Saida
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) {
    $task = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op))
    $task.Wait() | Out-Null
    $task.Result
}

$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices |
    Where-Object { $_.DisplayName -like "*$Voz*" -and $_.Language -eq "pt-BR" } | Select-Object -First 1
if (-not $voice) { throw "Voz pt-BR '$Voz' não encontrada." }
$synth.Voice = $voice

$stream = Await ($synth.SynthesizeTextToStreamAsync($Texto)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
$size = [uint32]$stream.Size
$null = Await ($reader.LoadAsync($size)) ([uint32])
$bytes = New-Object byte[] $size
$reader.ReadBytes($bytes)
[System.IO.File]::WriteAllBytes($Saida, $bytes)
