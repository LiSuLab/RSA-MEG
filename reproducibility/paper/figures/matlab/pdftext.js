// pdftext.js (EXEC-FIG): print the text of each PDF given on the command line (PDFKit via JXA), one block per file.
ObjC.import('PDFKit');
function run(argv) {
  var out = [];
  for (var i = 0; i < argv.length; i++) {
    var url = $.NSURL.fileURLWithPath(argv[i]);
    var doc = $.PDFDocument.alloc.initWithURL(url);
    var s = doc.isNil() ? '<<unreadable>>' : ObjC.unwrap(doc.string);
    out.push('=== ' + argv[i] + '\n' + s);
  }
  return out.join('\n');
}
