# Persistent Windows WinRT OCR Worker (zero pip dependencies, ~0.2s per frame after warm start)
# Protocol: reads one absolute image path per line from stdin; prints one JSON line to stdout.

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.FileAccessMode, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null

$ocrEngine = $null
$langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
foreach ($l in $langs) {
    if ($l.LanguageTag -like "zh-*") {
        $ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($l)
        break
    }
}
if ($null -eq $ocrEngine) {
    $ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $ocrEngine) {
    [Console]::Out.WriteLine('{"error":"No WinRT OCR recognizer available"}')
    [Console]::Out.Flush()
    exit 1
}

[Console]::Out.WriteLine('{"ready":true,"lang":"' + $ocrEngine.RecognizerLanguage.LanguageTag + '"}')
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    $imgPath = $line.Trim()
    if ($imgPath -eq "" -or $imgPath -eq "__EXIT__") { break }

    $fs = $null
    $stream = $null
    $bitmap = $null
    try {
        $fs = [System.IO.File]::OpenRead($imgPath)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $width = $bitmap.PixelWidth
        $height = $bitmap.PixelHeight
        $ocrRes = Await-WinRT ($ocrEngine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])

        $linesOut = New-Object System.Collections.ArrayList
        foreach ($ol in $ocrRes.Lines) {
            $wordsOut = New-Object System.Collections.ArrayList
            foreach ($w in $ol.Words) {
                $r = $w.BoundingRect
                [void]$wordsOut.Add(@{
                    t = $w.Text
                    x = [math]::Round($r.X, 1)
                    y = [math]::Round($r.Y, 1)
                    w = [math]::Round($r.Width, 1)
                    h = [math]::Round($r.Height, 1)
                })
            }
            [void]$linesOut.Add(@{
                t = $ol.Text
                words = $wordsOut
            })
        }

        $angleVal = 0.0
        if ($null -ne $ocrRes.TextAngle) {
            $angleVal = [double]$ocrRes.TextAngle
        }
        $payload = @{
            width = $width
            height = $height
            angle = [math]::Round($angleVal, 4)
            lines = $linesOut
        }
        $json = $payload | ConvertTo-Json -Depth 6 -Compress

        # Release file handle BEFORE writing stdout so Python caller can unlink the temp file cleanly.
        if ($null -ne $bitmap) { $bitmap.Dispose(); $bitmap = $null }
        if ($null -ne $stream) { $stream.Dispose(); $stream = $null }
        if ($null -ne $fs) { $fs.Dispose(); $fs = $null }

        [Console]::Out.WriteLine($json)
        [Console]::Out.Flush()
    } catch {
        if ($null -ne $bitmap) { try { $bitmap.Dispose() } catch {} }
        if ($null -ne $stream) { try { $stream.Dispose() } catch {} }
        if ($null -ne $fs) { try { $fs.Dispose() } catch {} }
        $msg = $_.Exception.ToString()
        $errObj = @{ error = $msg } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($errObj)
        [Console]::Out.Flush()
    }
}
