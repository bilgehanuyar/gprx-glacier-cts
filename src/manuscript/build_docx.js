// Build a .docx from the simple markup used in ms_v2.txt / supp_v2.txt.
// Usage: node build_docx.js <markup.txt> <figdir> <out.docx> [fill.json]
const fs = require('fs'), path = require('path');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ImageRun,
        AlignmentType, BorderStyle, LevelFormat, ShadingType, PageNumber, Footer } = require('docx');
const [src, figdir, out, fillp] = process.argv.slice(2);
let text = fs.readFileSync(src, 'utf8');
const fill = fillp && fs.existsSync(fillp) ? JSON.parse(fs.readFileSync(fillp, 'utf8')) : {};
text = text.replace(/\{\{(\w+)\}\}/g, (m, k) => (k in fill ? fill[k] : `[[PENDING ${k}]]`));
const FONT = 'Times New Roman', SZ = 24;
function runs(s, opt = {}) {      // [[PENDING ...]] highlighted; superscript digits stay as unicode
  return s.split(/(\[\[PENDING [^\]]+\]\])/).filter(x => x).map(x =>
    x.startsWith('[[PENDING') ? new TextRun({ text: x, highlight: 'yellow', font: FONT, size: opt.size || SZ })
      : new TextRun({ text: x, font: FONT, size: opt.size || SZ, bold: opt.bold, italics: opt.italics }));
}
const body = [], lines = text.split('\n'); let i = 0;
const W = 9360; // 6.5 in text width (Letter, 1 in margins)
const border = { style: BorderStyle.SINGLE, size: 4, color: '999999' };
while (i < lines.length) {
  const l = lines[i];
  if (!l.trim()) { i++; continue; }
  if (l.startsWith('#T ')) body.push(new Paragraph({ heading: HeadingLevel.TITLE, children: runs(l.slice(3), { size: 32, bold: true }), spacing: { after: 240 } }));
  else if (l.startsWith('### ')) body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(l.slice(4), { bold: true, italics: true }) }));
  else if (l.startsWith('## ')) body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(l.slice(3), { bold: true, size: 26 }) }));
  else if (l.startsWith('- ')) body.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, alignment: AlignmentType.JUSTIFIED, children: runs(l.slice(2)), spacing: { after: 60, line: 360 } }));
  else if (l.startsWith('R ')) body.push(new Paragraph({ children: runs(l.slice(2), { size: 22 }), indent: { left: 360, hanging: 360 }, spacing: { after: 80 } }));
  else if (l.startsWith('F ')) {
    const [fn, cap] = l.slice(2).split('|'); const fp = path.join(figdir, fn);
    const buf = fs.readFileSync(fp); const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); const wd = 600, ht = Math.round(wd * h / w);
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [new ImageRun({ type: 'png', data: buf, transformation: { width: wd, height: ht }, altText: { title: fn, description: cap, name: fn } })] }));
    body.push(new Paragraph({ children: runs(cap, { size: 20 }), spacing: { after: 240 } }));
  } else if (l.startsWith('TABLE ')) {
    body.push(new Paragraph({ keepNext: true, children: runs(l.slice(6), { size: 20 }), spacing: { before: 120, after: 80 } }));
    const rows = []; i++;
    while (i < lines.length && lines[i].includes(' | ')) { rows.push(lines[i].split(' | ')); i++; }
    const nc = rows[0].length; const first = nc === 2 ? 3400 : nc > 6 ? 1500 : rows[0][0] === 'Seed' || rows[0][0] === '#' ? 700 : 3000;
    const cw = [first, ...Array(nc - 1).fill(Math.floor((W - first) / (nc - 1)))]; cw[nc - 1] += W - cw.reduce((a, b) => a + b, 0);
    body.push(new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: cw, rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, children: r.map((c, ci) => new TableCell({
      width: { size: cw[ci], type: WidthType.DXA }, borders: { top: border, bottom: border, left: border, right: border },
      shading: ri === 0 ? { type: ShadingType.CLEAR, fill: 'EEEEEE', color: 'auto' } : undefined, margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ children: runs(c, { size: 19, bold: ri === 0 }) })] })) })) }));
    body.push(new Paragraph({ children: [], spacing: { after: 120 } }));
    continue;
  } else body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, children: runs(l.startsWith('P ') ? l.slice(2) : l), spacing: { after: 120, line: 360 } }));
  i++;
}
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: SZ } } }, paragraphStyles: [
    { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
    { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 360, after: 120 }, keepNext: true, outlineLevel: 0 } },
    { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 240, after: 80 }, keepNext: true, outlineLevel: 1 } }] },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } }, ...(process.env.NOLINES ? {} : { lineNumbers: { countBy: 1, restart: 'continuous' } }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: body }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log('wrote', out); });
