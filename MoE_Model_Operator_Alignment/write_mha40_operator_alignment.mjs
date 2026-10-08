import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import {Workbook} from '@oai/artifact-tool';

const input=JSON.parse(await fs.readFile(process.argv[2],'utf8'));
const workbook=Workbook.create();
const sheet=workbook.worksheets.add('Operators');
const matrix=[input.headers,...input.rows];
const range=sheet.getRangeByIndexes(0,0,matrix.length,input.headers.length);
range.values=matrix;
sheet.freezePanes.freezeRows(1);
workbook.recalculate();
const output=range.values;
assert.deepEqual(output,matrix);
console.log((await workbook.inspect({kind:'table',range:'Operators!M1:W6',include:'values',
  tableMaxRows:6,tableMaxCols:11,maxChars:1900})).ndjson);
sheet.getRange('M1:W7').format.font={name:'Arial',size:10};
sheet.getRange('M1:W7').format.columnWidth=20;
sheet.getRange('M1:M7').format.columnWidth=8;
sheet.getRange('S1:S7').format.columnWidth=8;
sheet.getRange('O1:O7').format.columnWidth=42;
sheet.getRange('Q1:Q7').format.columnWidth=28;
sheet.getRange('R1:R7').format.columnWidth=38;
sheet.getRange('U2:U7').setNumberFormat('0.000000');
sheet.getRange('W2:W7').setNumberFormat('0.000000');
workbook.recalculate();
const preview=await workbook.render({sheetName:'Operators',range:'M1:W7',scale:1,format:'png'});
await fs.writeFile(path.join(path.dirname(process.argv[2]),'mha40-alignment-preview.png'),new Uint8Array(await preview.arrayBuffer()));
const escape=value=>{
  if(value===null||value===undefined)return '';
  const text=String(value);
  return /[",\r\n]/.test(text)?'"'+text.replaceAll('"','""')+'"':text;
};
const csv='\ufeff'+output.map(row=>row.map(escape).join(',')).join('\r\n')+'\r\n';
await fs.writeFile(path.join(input.output_directory,input.filename),csv,'utf8');
console.log('Exported',input.rows.length,'MHA40 operator rows');
process.exit(0);
