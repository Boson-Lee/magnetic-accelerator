# 匯出 Word 與 PDF：md-to-word 產生 docx，再以 Word 設定跨頁規則、更新目錄並輸出 PDF。
# 用法：powershell -File export_word.ps1 -Md 磁力加速器_書面報告.md
param([Parameter(Mandatory = $true)][string]$Md, [switch]$Compact)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Docx = [IO.Path]::ChangeExtension((Join-Path $Root $Md), ".docx")
$Pdf = [IO.Path]::ChangeExtension((Join-Path $Root $Md), ".pdf")
md-to-word $Md --preset zh-tw-academic -o $Docx | Out-Null
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
try {
    $doc = $w.Documents.Open($Docx)
    if ($Compact) {                                          # 精華版：大標題不強制換頁
        foreach ($para in $doc.Paragraphs) { if ($para.Format.PageBreakBefore) { $para.Format.PageBreakBefore = 0 } }
        foreach ($st in @(-2, -3)) { $doc.Styles.Item($st).ParagraphFormat.PageBreakBefore = 0 }
        foreach ($para in $doc.Paragraphs) { if ($para.OutlineLevel -eq 10) { $para.KeepWithNext = 0; $para.KeepTogether = 0 } }   # 內文段落不連鎖同頁
    }
    foreach ($t in $doc.Tables) {
        $t.Rows.AllowBreakAcrossPages = 0
        $t.Range.ParagraphFormat.KeepWithNext = -1          # 整張表放在同一頁
        $t.Rows.Last.Range.ParagraphFormat.KeepWithNext = 0
        $prev = $t.Range.Previous(4, 1)                      # 表題與表格同頁
        if ($prev) { $prev.ParagraphFormat.KeepWithNext = -1 }
        if ($t.Columns.Count -ge 7) { $t.Range.Font.Size = 9; $t.AutoFitBehavior(2) }
    }
    foreach ($s in $doc.InlineShapes) { $s.Range.Paragraphs(1).KeepWithNext = -1 }   # 圖與圖說同頁
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17)
    "pages: " + $doc.ComputeStatistics(2)
    $doc.Close()
} finally { $w.Quit() }
