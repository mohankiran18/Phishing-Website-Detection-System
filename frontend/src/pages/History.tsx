import {type FormEvent,useEffect,useState} from "react";
import {Download,Search,Trash2} from "lucide-react";
import EmptyState from "../components/EmptyState";
import ReportLibrary from "../components/ReportLibrary";
import {api,errorMessage} from "../services/api";
import type {HistoryItem,HistoryPage} from "../types";

export default function History(){
 const[data,setData]=useState<HistoryPage|null>(null),[q,setQ]=useState(""),[label,setLabel]=useState(""),[page,setPage]=useState(1),[error,setError]=useState(""),[refresh,setRefresh]=useState(0);
 async function load(){try{setData(await api.history({page,page_size:20,label:label||undefined,q:q||undefined}));setError("");}catch(e){setError(errorMessage(e));}}
 useEffect(()=>{void load();},[page,label,refresh]);
 async function search(e:FormEvent){e.preventDefault();setPage(1);try{setData(await api.history({page:1,page_size:20,label:label||undefined,q:q||undefined}));setError("");}catch(e){setError(errorMessage(e));}}
 async function exportCsv(){try{const blob=await api.exportHistory(),href=URL.createObjectURL(blob),a=document.createElement("a");a.href=href;a.download="phishing-scan-history.csv";a.click();window.setTimeout(()=>URL.revokeObjectURL(href),1000);}catch(e){setError(errorMessage(e));}}
 async function clear(){if(!window.confirm("Clear all local scan history and generated reports?"))return;try{await api.clearHistory();setRefresh(value=>value+1);}catch(e){setError(errorMessage(e));}}
 return <div className="page-stack"><div className="page-heading"><div><div className="eyebrow">LOCAL RECORDS</div><h1>Scan history</h1><p>Stored URL origins only. Paths, query values, credentials, and fragments are omitted.</p></div><div className="heading-actions"><button className="button-secondary" onClick={exportCsv}><Download size={16}/> Export CSV</button><button className="button-danger-ghost" onClick={clear}><Trash2 size={16}/> Clear</button></div></div>{error&&<div className="inline-alert">{error}</div>}
  <section className="panel"><form className="history-filters" onSubmit={search}><label className="search-field"><Search size={16}/><input value={q} onChange={e=>setQ(e.target.value)} placeholder="Search stored origins" maxLength={128}/></label><select value={label} onChange={e=>{setLabel(e.target.value);setPage(1);}}><option value="">All classifications</option><option value="phishing">Phishing</option><option value="legitimate">Legitimate</option></select><button className="button-secondary">Search</button><span>{data?.total??0} records</span></form>{data?.items.length?<><HistoryTable items={data.items}/><div className="pagination"><span>Page {data.page} of {Math.max(1,Math.ceil(data.total/data.page_size))}</span><div><button className="button-secondary" disabled={page<=1} onClick={()=>setPage(page-1)}>Previous</button><button className="button-secondary" disabled={page*data.page_size>=data.total} onClick={()=>setPage(page+1)}>Next</button></div></div></>:<EmptyState title={data?"No matching scan history":"History API unavailable"} body="Run a scan to create an actual local record."/>}</section>
  <ReportLibrary key={refresh}/>
 </div>;
}
function HistoryTable({items}:{items:HistoryItem[]}){return <div className="table-scroll"><table><thead><tr><th>Destination origin</th><th>Prediction</th><th>Risk</th><th>SVM score</th><th>Time</th></tr></thead><tbody>{items.map(x=><tr key={x.id}><td className="url-cell">{x.url_display}</td><td><span className={`label-chip ${x.prediction==="phishing"?"danger":"safe"}`}>{x.prediction}</span></td><td>{x.risk_score} · {x.risk_level}</td><td>{x.decision_score.toFixed(3)}</td><td>{new Date(x.created_at).toLocaleString()}</td></tr>)}</tbody></table></div>}
