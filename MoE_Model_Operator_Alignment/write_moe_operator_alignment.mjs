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
console.log((await workbook.inspect({kind:'table',range:'Operators!U1:AF5',include:'values',
  tableMaxRows:5,tableMaxCols:12,maxChars:1700})).ndjson);
// Internal preview of symbolic formulas and numerical operation counts.
sheet.getRange('U1:AF6').format.font={name:'Arial',size:10};
sheet.getRange('U1:AF6').format.columnWidth=20;
sheet.getRange('W1:W6').format.columnWidth=38;
sheet.getRange('Y1:Z6').format.columnWidth=34;
sheet.getRange('AA1:AA6').format.columnWidth=48;
sheet.getRange('AD2:AD6').setNumberFormat('0.000000');
sheet.getRange('AF2:AF6').setNumberFormat('0.000000');
workbook.recalculate();
const preview=await workbook.render({sheetName:'Operators',range:'U1:AF6',scale:1,format:'png'});
await fs.writeFile(path.join(path.dirname(process.argv[2]),'moe-alignment-preview.png'),new Uint8Array(await preview.arrayBuffer()));
const escape=value=>{
  if(value===null||value===undefined)return '';
  const text=String(value);
  return /[",\r\n]/.test(text)?'"'+text.replaceAll('"','""')+'"':text;
};
const csv='\ufeff'+output.map(row=>row.map(escape).join(',')).join('\r\n')+'\r\n';
await fs.writeFile(path.join(input.output_directory,input.filename),csv,'utf8');
console.log('Exported',input.rows.length,'operator rows');
process.exit(0);
