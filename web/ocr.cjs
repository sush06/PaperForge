const {createWorker, PSM} = require('tesseract.js')
const {langPath} = require('@tesseract.js-data/eng')

async function recognize() {
  const chunks = []
  for await (const c of process.stdin) chunks.push(c)
  const worker = await createWorker('eng', 1, {langPath, cacheMethod:'none'})
  try {
    await worker.setParameters({tessedit_pageseg_mode:PSM.SINGLE_BLOCK})
    const {data} = await worker.recognize(Buffer.concat(chunks), {}, {blocks:true})
    const words = (data.blocks || []).flatMap(b=>b.paragraphs.flatMap(p=>p.lines.flatMap(l=>l.words)))
    process.stdout.write(JSON.stringify(words.map(({text,bbox:{x0,y0,x1,y1}})=>
      ({text,left:x0,top:y0,right:x1,bottom:y1}))))
  } finally {await worker.terminate()}
}
recognize().catch(()=>process.exit(1))
