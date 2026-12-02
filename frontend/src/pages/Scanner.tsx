import {type FormEvent,useState} from "react";
import {AlertTriangle,LoaderCircle,ScanLine,ShieldAlert} from "lucide-react";
import PredictionCard from "../components/PredictionCard";
import ReportPanel from "../components/ReportPanel";
import AIExplanationCard from "../components/AIExplanationCard";
import {api,errorMessage} from "../services/api";
import type {Analysis} from "../types";

export default function Scanner(){
 const[url,setUrl]=useState(""),[result,setResult]=useState<Analysis|null>(null),[loading,setLoading]=useState(false),[error,setError]=useState("");
 async function submit(e:FormEvent){e.preventDefault();setError("");setResult(null);setLoading(true);try{setResult(await api.analyze(url));}catch(err){setError(errorMessage(err));}finally{setLoading(false);}}
 return <div className="page-stack"><div className="page-heading"><div><div className="eyebrow">URL SCANNER</div><h1>Inspect a destination</h1><p>Classify the URL string locally. The API does not visit the website.</p></div><span className="secure-pill"><ShieldAlert size={16}/> No page fetching</span></div>
  <section className="panel scanner-panel"><div className="scanner-icon"><ScanLine/></div><h2>Scan one URL</h2><p>Get a hybrid model classification and descriptive URL signals.</p><form onSubmit={submit}><label htmlFor="scan-url">Website URL</label><div className="input-row"><input id="scan-url" required maxLength={4096} autoComplete="off" spellCheck={false} value={url} onChange={e=>setUrl(e.target.value)} placeholder="https://example.com/account"/><button className="button-primary" disabled={loading||!url.trim()}>{loading?<LoaderCircle className="spin"/>:<ScanLine/>}{loading?"Analyzing":"Analyze URL"}</button></div><div className="input-hint"><span>Maximum 4,096 characters</span><span>No page content or credentials are requested</span></div></form>{error&&<div className="inline-alert"><AlertTriangle size={16}/>{error}</div>}</section>
  {loading&&<div className="loading-panel"><LoaderCircle className="spin"/><strong>Analyzing URL</strong><span>Running the local hybrid model and requesting a Gemini explanation…</span></div>}
  {result&&<><PredictionCard result={result} onAgain={()=>{setResult(null);setUrl("");document.getElementById("scan-url")?.focus();}}/><AIExplanationCard result={result}/><ReportPanel scanId={result.scan_id} url={result.input_url}/></>}
  <section className="panel explanation-panel"><div className="section-title">How to read a result</div><div className="explain-grid"><div><strong>Model decision</strong><p>The raw LinearSVC score uses zero as its class boundary. It is not a probability.</p></div><div><strong>Heuristic risk</strong><p>A separate fixed point system summarizes URL characteristics; it is not model confidence.</p></div><div><strong>Characteristics</strong><p>URL features provide context. No individual feature proves a URL is phishing.</p></div></div></section>
 </div>;
}
