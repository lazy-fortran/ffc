// Runs a module like starter.hex runs a program under Linux: node run.js PROGRAM < INPUT > OUTPUT
import { readFileSync, writeSync } from 'node:fs';
import { run } from './starter.js';

const input = readFileSync(0);
let taken = 0, output = [];
const send = () => { const bytes = Buffer.from(output); output = []; for (let at = 0; at < bytes.length;) at += writeSync(1, bytes, at); };
const status = run(readFileSync(process.argv[2]), () => (taken < input.length ? input[taken++] : -1),
  (byte) => { if (output.push(byte) === 65536) send(); }, (byte) => writeSync(2, Buffer.from([byte])));
send();
process.exitCode = status;
