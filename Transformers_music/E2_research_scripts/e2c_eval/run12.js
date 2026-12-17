var window = this;
load('/private/tmp/claude-501/-Users-alexbarrachina--claude-spares-spare-B45n9H/47ccb2db-4f32-486c-b1f4-50ea80308cc3/scratchpad/abcjs_src/abcjs-basic.js');
var data = JSON.parse(readFile(arguments[0]));
data.forEach(function (abc) {
  var t = ABCJS.parseOnly(abc)[0], a = t.setUpAudio({});
  var tr = a.tracks.map(function (t) { return t.filter(function (e) { return e.cmd === 'note'; }).map(function (e) { return [e.pitch, Math.round(e.start * 10000) / 10000]; }); });
  print(JSON.stringify({w: (t.warnings || []).length, t: tr}));
});
