// Run the actual worklet with synthetic stereo frames and transferable buffers.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '../live_v60');
let Processor;
const captured = [];
class AudioWorkletProcessor {
  constructor() { this.port = {postMessage: value => {
    captured.push(structuredClone(value, {transfer:[value.samples.buffer]}));
  }}; }
}
const context = vm.createContext({AudioWorkletProcessor, Float32Array, ArrayBuffer,
  currentFrame:0, registerProcessor: (_, value) => {Processor=value;}});
vm.runInContext(fs.readFileSync(path.join(root,'audio-capture-worklet.js'),'utf8'),context);
const processor = new Processor();
let checked = 0;
for (let block=0;block<80;block++) {
  const left=Float32Array.from({length:128},(_,i)=>((block*128+i)%100)/200);
  const right=Float32Array.from(left,x=>-x/2);
  context.currentFrame=block*128;
  processor.process([[left,right]],[[new Float32Array(128)]]);
  if (captured.length) {
    const packet=captured.shift();
    assert.equal(packet.sourceFrame,checked);
    assert.equal(packet.droppedFrames,0);
    for(let i=0;i<packet.samples.length;i++) {
      const leftValue=Math.fround(((checked+i)%100)/200);
      const rightValue=Math.fround(-leftValue/2);
      assert.equal(packet.samples[i],Math.fround((leftValue+rightValue)/2));
    }
    checked+=packet.samples.length;
    processor.port.onmessage({data:{type:'recycle',buffer:packet.samples.buffer}});
  }
}
assert.equal(checked,10240);
const source=fs.readFileSync(path.join(root,'app.js'),'utf8');
const elements=new Map();
const get=id=>{if(!elements.has(id))elements.set(id,{textContent:'',dataset:{}});return elements.get(id);};
const renderSource=source.slice(source.indexOf('function render('),source.indexOf('\nasync function stop('));
const renderer=vm.createContext({$:get,speakResult:()=>{},Number,state:{selectedModel:{}},PROVISIONAL_THRESHOLD:.289});
vm.runInContext(renderSource,renderer);
renderer.render({status:'scored',score:3.233,probability:1/(1+Math.exp(-3.233)),threshold:.2890700399875637,drone:true},27);
assert.equal(get('resultText').textContent,'Drone candidate');
assert.match(get('resultNote').textContent,/96.2%/);
renderer.render({status:'standby',reason:'quiet',window_rms_dbfs:-100,quiet_gate_dbfs:-80},1);
assert.equal(get('resultText').textContent,'Quiet input');
assert.equal(get('scoreValue').textContent,'—');
console.log(JSON.stringify({worklet_samples_bit_exact:checked,stereo_average:'PASS',source_frames:'PASS',
  screenshot_logit_3_233_display:'96.2%',quiet_clears_score:'PASS'},null,2));
