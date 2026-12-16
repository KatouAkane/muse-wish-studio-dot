"""G6 local note capture: exact clock/target checks and mounted generated-IIFE witness."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
ESBUILD = ROOT / "plugin" / "node_modules" / "esbuild"
CORE_PROBE = r"""
const assert=require('node:assert/strict'), path=require('node:path'), vm=require('node:vm');
const root=process.argv[2], moduleOut={exports:{}};
const bin=require(path.join(root,'plugin/node_modules/esbuild'));
const text=bin.buildSync({absWorkingDir:root,entryPoints:['frontend/src/interactions/note-capture.ts'],
  bundle:true,platform:'node',format:'cjs',write:false}).outputFiles[0].text;
vm.runInNewContext(text,{exports:moduleOut.exports,module:moduleOut});
const {keyboardPitch,midiNote,PianoTake,capturePin,captureStillCurrent,validCapturedNotes}=moduleOut.exports;
const native=x=>JSON.parse(JSON.stringify(x));
assert.equal(keyboardPitch('KeyZ'),48); assert.equal(keyboardPitch('KeyM'),59);
assert.equal(keyboardPitch('KeyQ'),60); assert.equal(keyboardPitch('Digit7'),70);
assert.equal(keyboardPitch('KeyU'),71); assert.equal(keyboardPitch('Space'),null);
assert.deepEqual(native(midiNote(Uint8Array.of(0x94,64,73))),{type:'on',channel:4,pitch:64,velocity:73});
assert.equal(midiNote([0x94,64,0]).type,'off'); assert.equal(midiNote([0x84,64,1]).type,'off');
assert.deepEqual(native(midiNote([0xb4,123,0])),{type:'clear',channel:4});
for(const bad of [[0xf0,0,0],[0x90,15,88],[0x90,60],[0x90,60,128],[0xb0,64,127],[0xe0,60,1]]) assert.equal(midiNote(bad),null);
const take=new PianoTake(120,12,0,1000);
assert.equal(take.on('k:a',60,94,1125),true);
assert.equal(take.on('k:a',60,94,1150),false);
assert.equal(take.on('m:4:60',60,73,1125),true);
assert.equal(take.on('k:b',48,94,2375),true);
take.off('k:a',1375); take.off('m:4:60',1500); // Older release cannot turn the clock backward.
assert.equal(take.on('k:c',62,94,2500),false); // End of a 6/8 bar at 120 quarter-note BPM.
const rows=native(take.finish(3000));
assert.deepEqual(rows,[{pitch:60,velocity:94,beat:.25,duration:2.5},
  {pitch:60,velocity:73,beat:.25,duration:2.5},{pitch:48,velocity:94,beat:2.75,duration:.25}]);
assert.equal(validCapturedNotes(rows,12),true);
assert.equal(validCapturedNotes([{pitch:48,velocity:94,beat:2.75,duration:.5}],12),false);
const bounds=new PianoTake(120,200,0,0);
for(let i=0;i<24;i++) assert.equal(bounds.on('m:'+i,60,71,0),true);
assert.equal(bounds.on('m:extra',60,71,0),false); bounds.release('m:',1);
for(let i=24;i<256;i++){assert.equal(bounds.on('k:'+i,60,71,1),true);bounds.off('k:'+i,2);}
assert.equal(bounds.on('extra',60,71,2),false); assert.equal(bounds.finish(2).length,256);
const section={id:'s',bars:1,locked:false}, bp={bpm:120,time_sig:'6/8',tracks_mix:[]};
const project={project_id:'p',active_variant:'A',revision:8};
const queue={dirty:false,patch:null,hasConflict:false,hasInFlight:false}, notes=[];
const scope={state:{activeSectionId:'s',activeTab:'pianoroll',rollLayer:'melody_notes',currentProject:project},
  _viewGen:4,global:{document:{hidden:false}},rollDrag:{mode:null},getPendingSaveState:()=>queue,
  getActiveSection:()=>section,getBlueprint:()=>bp,rollTrackName:()=>'vocal',rollEvents:()=>notes,barLength:()=>3};
const pin=capturePin(scope); assert.equal(pin.steps,12); assert.equal(pin.revision,8);
assert.equal(captureStillCurrent(scope,pin,true),true);
notes.push({pitch:64,beat:.25,duration:.25}); assert.equal(captureStillCurrent(scope,pin,true),false); notes.pop();
queue.hasConflict=true; assert.equal(capturePin(scope),null); queue.hasConflict=false;
section.locked=true; assert.equal(capturePin(scope),null); section.locked=false;
project.revision++; assert.equal(captureStillCurrent(scope,pin),false); project.revision--;
scope._viewGen++; assert.equal(captureStillCurrent(scope,pin),false);
console.log('G6_NOTE_CORE_PASS');
"""


@unittest.skipUnless(NODE and ESBUILD.is_dir(), "pinned Node/esbuild unavailable")
class G6NoteInputTest(unittest.TestCase):
    def test_capture_grid_signed_time_and_exact_target(self):
        result = subprocess.run([NODE, "-", str(ROOT)], input=CORE_PROBE, text=True,
                                encoding="utf-8", capture_output=True, timeout=20, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("G6_NOTE_CORE_PASS", result.stdout)

    def test_mounted_chromium_input_and_existing_pattern_save(self):
        chrome = next((path for name in ("google-chrome", "chromium", "chromium-browser", "msedge")
                       if (path := shutil.which(name))), None)
        if not chrome:
            self.skipTest("Chromium executable unavailable; no mounted MIDI witness on this machine")
        result = subprocess.run([NODE, str(ROOT / "tests/g6_live_note_input_chromium.cjs"), chrome],
                                text=True, encoding="utf-8", capture_output=True, timeout=95, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("G6_NOTE_BROWSER_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
