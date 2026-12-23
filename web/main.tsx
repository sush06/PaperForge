import {useState,useEffect,useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {BarChart,Bar,CartesianGrid,XAxis,YAxis,ResponsiveContainer,Tooltip,Legend} from 'recharts'
import {FileText,ScanLine,ChartNoAxesColumn,Upload,Minus,Plus,Scan,Download,Table2,Braces,ShieldCheck,RotateCcw,Clock3,CheckCircle2,AlertCircle,LoaderCircle,ChevronDown,Layers3} from 'lucide-react'
import '@fontsource-variable/inter'
import './style.css'

type Fields=Record<string,string>
type Score={micro_f1:number,document_exact_match:number,p50_s:number}
type Result={overall:Score,conditions:Record<string,Score>,visible:{recall:number},hidden:{unsupported_rate:number}}
type Status={engines:string[],results:Record<string,Result>,revision:string,hosted:boolean}
type Output={fields:Fields,preview:string,seconds:number,digest:string,alternative?:Fields,source?:'saved'|'live'|'imported'}
const names:Fields={vendor:'Vendor',invoice_id:'Invoice number',date:'Invoice date',subtotal:'Subtotal',tax:'Tax',total:'Total'}
const engines:Fields={space:'E4 (Hugging Face)',ocr:'Tesseract OCR (offline)',compare:'OCR + E4',base:'Qwen3-VL · Base',e4:'E4 (local GPU)'}
const examples:Fields={clean:'Clean',blur:'Blurred',resolution:'Low resolution',missing:'Missing ID',covered:'Covered ID'}
const runs=['Base model','Clean training','Mixed training','Scaled training','Abstention','Layout diversity']
const conditions:Fields={'clean/0':'Clean','blur/3':'Heavy blur','resolution/3':'Low resolution','missing/1':'Missing fields','covered/1':'Covered fields'}
const pct=(n:number)=>(100*n).toFixed(1)+'%'
const csv=(v:string)=>'"'+(/^[\s]*[=+@\-]/.test(v)?"'":"")+v.replaceAll('"','""')+'"'

function Bench({results}:{results:Status['results']}){
 const [a,setA]=useState('E2'),[b,setB]=useState('E4')
 const keys=Object.keys(results)
 if(!results[a]||!results[b])return <p>Validation reports unavailable. Check results/ablations.</p>
 const data=Object.entries(conditions).map(([key,label])=>({label,...Object.fromEntries(keys.map(id=>[id,+((results[id].conditions[key].micro_f1)*100).toFixed(1)]))}))
 return <>
 <div className="heading"><div><p className="kicker">Development validation</p><h1>Model benchmarks</h1><p>500 synthetic pages · 100 invoices · 5 conditions · One training seed</p></div></div>
 <section className="bench"><div className="row wrap"><h2>Field F1 by condition</h2><div className="flex gap-2">{[a,b].map((v,i)=><select key={i} aria-label={'Model '+(i+1)} value={v} onChange={e=>(i?setB:setA)(e.target.value)}>{keys.map(k=><option key={k} disabled={k===(i?a:b)} value={k}>{k} · {runs[+k[1]]}</option>)}</select>)}</div></div>
 <div className="scroll"><div style={{minWidth:570,height:300}}><ResponsiveContainer><BarChart data={data} margin={{top:26,right:18,left:0,bottom:0}}><CartesianGrid vertical={false} stroke="#e8e9ef"/><XAxis dataKey="label" tickLine={false} axisLine={false} fontSize={12}/><YAxis domain={[0,100]} unit="%" axisLine={false} tickLine={false} fontSize={11}/><Tooltip formatter={v=>v+'%'}/><Legend/><Bar dataKey={a} fill="#423bd1" radius={[4,4,0,0]} maxBarSize={45}/><Bar dataKey={b} fill="#0e9480" radius={[4,4,0,0]} maxBarSize={45}/></BarChart></ResponsiveContainer></div></div></section>
 <section className="bench"><h2>All experiments</h2><div className="scroll"><table><thead><tr>{['Model','Field F1','Exact match','Visible recall','Unsupported','Median time'].map(s=><th key={s}>{s}</th>)}</tr></thead>
 <tbody>{Object.entries(results).map(([id,r])=><tr key={id} className={id===a||id===b?'highlight':''}><td>{id} · {runs[+id[1]]}</td><td>{pct(r.overall.micro_f1)}</td><td>{pct(r.overall.document_exact_match)}</td><td>{pct(r.visible.recall)}</td><td>{pct(r.hidden.unsupported_rate)}</td><td>{r.overall.p50_s.toFixed(2)} s</td></tr>)}</tbody></table></div>
 <p>Unsupported answers are values supplied for 200 missing or covered targets. All six runs used Qwen3-VL-4B on a T4. Real invoices may behave differently.</p></section></>
}

function Lab({available,revision}:{available:string[],revision:string}){
 const [example,setExample]=useState(''),[importError,setImportError]=useState('')
 const importInput=useRef<HTMLInputElement>(null)
 const preferred=available.includes('e4')?'e4':'space'
 const [pending,setPending]=useState(false)
 const [file,setFile]=useState<File>(), [engine,setEngine]=useState(preferred), [data,setData]=useState<Output>(), [fields,setFields]=useState<Fields>({})
 const [error,setError]=useState(''),[busy,setBusy]=useState(false),[zoom,setZoom]=useState(100),[drag,setDrag]=useState(false)
 const input=useRef<HTMLInputElement>(null),task=useRef(0)
 async function run(f?:File,id=example?preferred:engine,kind='',confirmed=false){
   const token=++task.current
   setPending(false)
   setExample(kind);setImportError('')
   setError('');setBusy(true);setZoom(100);setFields({});setData(undefined);setFile(f);setEngine(id)
   try{
     if(f&&f.size>10485760)throw Error('Choose a file up to 10 MB.')
     if(id==='space'&&!confirmed){setPending(true);return}
     const headers:Record<string,string>=id==='space'?{'X-PaperForge-Consent':'send-page'}:{}
     const r=kind?await fetch('/api/examples/'+kind):await fetch('/api/extract?engine='+id,{method:'POST',headers,body:f??await (await fetch('/api/sample')).blob()})
     const result=await r.json()
     if(!r.ok)throw Error(result.detail||'Could not process this file.')
     if(task.current===token){setData(result);setFields(result.fields)}
   }catch(e){if(task.current===token)setError(e instanceof Error?e.message:'Unable to extract fields.')}
   finally{if(task.current===token)setBusy(false)}
 }
 useEffect(()=>{void run()},[])
 async function importResult(f:File){
   const token=task.current
   try{
     if(!data||f.size>65536)throw Error()
     const result=JSON.parse(await f.text())
     if(token!==task.current)return
     if(result.engine!=='e4'||result.revision!==revision||result.digest!==data.digest||
       !result.fields||typeof result.fields!=='object'||Array.isArray(result.fields)||
       Object.entries(result.fields).some(([k,v])=>!Object.hasOwn(names,k)||typeof v!=='string'))throw Error()
     setImportError('');setData({...data,alternative:result.fields,source:'imported'})
   }catch{if(token===task.current)setImportError('Select the E4 JSON for this exact exported PNG and model revision.')}
 }
 const count=Object.keys(names).filter(k=>fields[k]?.trim()).length
 const edited=Object.keys(names).some(k=>(fields[k]??'')!==(data?.fields[k]??''))
 function save(format:string){
   const keys=Object.keys(names), all=Object.fromEntries(keys.map(k=>[k,fields[k]?.trim()||null]))
   const content=format==='json'?JSON.stringify(all,null,2):keys.join(',')+'\r\n'+keys.map(k=>csv(all[k]||'')).join(',')
   const link=document.createElement('a')
   link.href=URL.createObjectURL(new Blob([content],{type:format==='json'?'application/json':'text/csv;charset=utf-8'}))
   link.download=(file?.name.replace(/\.[^.]+$/,'')||'fieldwork')+'.'+format;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)
 }
 return <>
 <div className="heading wrap"><div><h1>Invoice workspace</h1><p>Extract, review and export invoice data.</p></div>
 <div className="flex gap-3 items-center">{file&&<button onClick={()=>run()}>Load sample</button>}<button className="primary" onClick={()=>input.current?.click()}><Upload/>Upload invoice</button></div>
 <input hidden type="file" ref={input} accept="application/pdf,image/png,image/jpeg" onChange={e=>{const f=e.target.files?.[0];if(f)run(f);e.target.value=''}}/></div>
 {error&&<div role="alert"><AlertCircle/>{error}<button onClick={()=>run(file,engine,example)}>Retry</button></div>}
 <div className="examples"><b>Compare with E4</b><span>Saved model predictions</span>
 {Object.entries(examples).map(([k,v])=><button key={k} aria-pressed={k===example} onClick={()=>run(undefined,'ocr',k)}>{v}</button>)}</div>
 <div className="workspace">
 <section className={'preview '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))setDrag(false)}} onDrop={e=>{e.preventDefault();setDrag(false);if(e.dataTransfer.files[0])run(e.dataTransfer.files[0])}}>
 <div className="row toolbar"><div className="flex items-center gap-2 min-w-0"><FileText className="text-indigo-600"/><b className="truncate">{file?.name||examples[example]||'Fieldwork Studio.png'}</b>{!file&&<small>Sample</small>}</div>
 <div className="flex items-center"><button aria-label="Zoom out" disabled={zoom<=50} onClick={()=>setZoom(zoom-25)}><Minus/></button>{zoom}%<button aria-label="Zoom in" disabled={zoom>=225} onClick={()=>setZoom(zoom+25)}><Plus/></button><button aria-label="Fit page" onClick={()=>setZoom(100)}><Scan/></button></div></div>
 <div className="canvas">{data?<img style={{width:zoom+'%',height:zoom+'%'}} src={data.preview} alt="Invoice page"/>:<div className="empty">{busy?<><LoaderCircle className="animate-spin"/>Reading invoice…</>:pending&&!file?<img src="/api/sample" alt="Synthetic invoice sample" style={{maxWidth:'100%',maxHeight:'100%'}}/>:<button onClick={()=>input.current?.click()}>Choose another file</button>}</div>}</div>
 <button className="drop" onClick={()=>input.current?.click()}><Upload/>Drop or browse · PDF, PNG, JPG · 1 page, up to 10 MB</button>
 {drag&&<div className="overlay">Drop invoice here</div>}</section>
 <section className="review"><div className="row"><h2>Extracted fields</h2><span className="badge" aria-live="polite">{busy?'Reading…':edited?'Edited':count+' / 6 found'}</span></div>
 <div className="engine"><Layers3/><select aria-label="Extraction engine" value={engine} disabled={!!example} onChange={e=>run(file,e.target.value)}>{Object.entries(engines).map(([k,v])=><option value={k} key={k} disabled={!available.includes(k)}>{v}{!available.includes(k)?' · GPU required':''}</option>)}</select><ChevronDown/>{data&&<span><Clock3/>{data.seconds.toFixed(2)} s</span>}</div>
 {pending&&<div className="transfer">
 <p>Send {file?.name||'the synthetic sample'} as a rendered page to PaperForge E4 on Hugging Face? The service temporarily stores uploads and results. Only send non-sensitive documents.</p>
 <div className="flex gap-2 flex-wrap"><button className="primary" onClick={()=>run(file,'space','',true)}>Send to E4</button>
 <button onClick={()=>run(file,'ocr')}>Use offline OCR</button></div></div>}
 {data&&engine==='ocr'&&!example&&<details className="transfer"><summary>Run E4 in Colab</summary>
 <p>Export this PNG, run it in the private E4 notebook, then import the JSON here. Only upload invoices you can share with Google Colab.</p>
 <div className="flex gap-2"><a download="invoice.png" href={data.preview}>Export PNG</a><button onClick={()=>importInput.current?.click()}>Import E4 JSON</button></div>
 <input ref={importInput} aria-label="E4 result file" hidden type="file" accept=".json" onChange={e=>{const f=e.target.files?.[0];if(f)importResult(f);e.target.value=''}}/>
 {importError&&<p role="alert">{importError}</p>}</details>}
 {data?.alternative&&<div className="pair"><div className="row"><b>OCR vs E4</b><small>{data.source==='saved'?'Saved E4':data.source==='live'?'Live E4':'Imported E4'}</small></div>
 <p>Choose a value to copy it into the review fields.</p>
 <div className="choices"><span>Field</span><b>OCR</b><b>E4</b>
 {Object.keys(names).map(k=><div className="choice" key={k}><span>{names[k]}</span>
 {[data.fields,data.alternative!].map((source,i)=><button key={i} title={source[k]||'Leave blank'} aria-label={'Use '+(i?'E4':'OCR')+' '+names[k]} onClick={()=>setFields({...fields,[k]:source[k]||''})}>{source[k]||'Blank'}</button>)}</div>)}</div>
 <button onClick={()=>setFields({...data.alternative})}>Use all E4 fields</button></div>}
 <div className="inputs">{Object.entries(names).map(([k,v])=>{
 const money=['subtotal','tax','total'].includes(k)
 return <label key={k} className={k}><span>{v}{!busy&&data&&!fields[k]?.trim()&&<em>Missing</em>}</span><div>{money&&<i>$</i>}<input aria-label={v} disabled={!data} value={fields[k]??''} placeholder={busy?'…':'Enter value'} onChange={e=>setFields({...fields,[k]:e.target.value})}/>{data&&fields[k]?.trim()&&<CheckCircle2 aria-label="Value present"/>}</div></label>})}</div>
 <p className="note">Check values against the invoice before exporting. Amounts are in USD.</p>
 <div className="row"><h3><Download/>Export data</h3>{edited&&<button className="reset" onClick={()=>setFields(data!.fields)}><RotateCcw/>Reset edits</button>}</div>
 <div className="grid grid-cols-2 gap-3 mt-3"><button disabled={!data} onClick={()=>save('json')}><Braces/>JSON</button><button disabled={!data} onClick={()=>save('csv')}><Table2/>CSV</button></div>
 </section></div></>
}

function App(){
 const [status,setStatus]=useState<Status>(),[bench,setBench]=useState(false),[failed,setFailed]=useState(false)
 useEffect(()=>{fetch('/api/status').then(r=>r.json()).then(setStatus).catch(()=>setFailed(true))},[])
 return <><header><div className="shell"><strong><svg viewBox="0 0 36 36" width="34" height="34" aria-hidden="true"><rect width="36" height="36" rx="9" fill="#5046dc"/><path d="M9 8h19l-4 6H9zm0 8h14l-4 6H9zm0 8h8l-8 6z" fill="white"/></svg>PaperForge</strong>
 <nav><button aria-pressed={!bench} onClick={()=>setBench(false)}><ScanLine/>Workspace</button><button aria-pressed={bench} onClick={()=>setBench(true)}><ChartNoAxesColumn/>Benchmarks</button></nav>
 <span className="privacy"><ShieldCheck/>{status?.hosted?'Hugging Face processing':status?'Local workspace':'Connecting'}</span></div></header>
 {status?.hosted&&<div className="shell"><p role="status">Invoices are sent to this Hugging Face Space. Only upload documents you have permission to process here.</p></div>}
 <main className="shell">{failed?<p>API unavailable. Start the PaperForge server and refresh.</p>:status?<><div hidden={bench}><Lab revision={status.revision} available={status.engines.includes('e4')?[...status.engines,'compare']:status.engines}/></div>{bench&&<Bench results={status.results}/>}</>:<p>Loading workspace…</p>}</main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
