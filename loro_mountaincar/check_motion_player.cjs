"use strict";
// Use the same decoder the page uses, then test all episodes against the saved observation hash.
const fs = require("node:fs");
const {createHash} = require("node:crypto");
const assert = require("node:assert/strict");
const path = require("node:path");
const measure=process.argv[2]==="--raw";
const doc = measure?null:fs.readFileSync(process.argv[2], "utf8");
const tmpl = fs.readFileSync(path.join(__dirname,"templates","mountaincar_tracks.html"),"utf8");
function piece(html, id) {
  const tag = new RegExp('<script id="'+id+'"[^>]*>([\\s\\S]*?)</script>');
  return html.match(tag)[1];
}
const physics=piece(tmpl,"physics");
if(!measure){
  assert.equal(physics,piece(doc,"physics"));
  new Function(piece(doc,"viewer"));  // syntax validation
}
const loadTrial=new Function(physics+"\nreturn loadTrial;")();
const D = JSON.parse(measure?fs.readFileSync(0,"utf8"):piece(doc,"archive-data"));
const hash = createHash("sha256");
let count=0, total=0, goals=0;
assert.equal(D.starts.length,64);
assert.equal(D.order.length,D.n_models);
for(const key of D.order) {
  const [,group,arm,s,b]=key.match(/^tracks\/(\w+)\/(\w+)_(\d+)\/b(\d+)\.npz$/);
  const ids=D.trials[group+"/"+arm][s][b];
  assert.equal(ids.length,64);
  for(const [i,id] of ids.entries()){
    const run=loadTrial(D,id,i);
    const b=new Uint8Array(run.states.buffer);
    if(measure)fs.writeSync(1,b);else hash.update(b);
    total+=run.T; goals+=Number(run.goal); count++;
  }
}
assert.equal(total,D.n_steps);
assert.equal(count,D.n_models*64);
if(measure)process.exit(0);
const sha=hash.digest("hex");
assert.equal(sha,D.observations_sha256,"replayed position or velocity differs from stored float32 observations");
console.log("CHECKED",count,"episodes",total,"steps",goals,"goals",sha);
