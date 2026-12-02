import axios from "axios";
import type { Analytics, Analysis, BatchResponse, Health, HistoryPage, ModelInfo, Prediction, ReportMetadata, ReportPage } from "../types";
const client=axios.create({baseURL:import.meta.env.VITE_API_BASE||"http://127.0.0.1:8000/api",timeout:30000,headers:{"Content-Type":"application/json"}});
export const api={
 health:async()=>(await client.get<Health>("/health")).data,
 modelInfo:async()=>(await client.get<ModelInfo>("/model-info")).data,
 predict:async(url:string)=>(await client.post<Prediction>("/predict",{url})).data,
 analyze:async(url:string)=>(await client.post<Analysis>("/analyze",{url},{timeout:120000})).data,
 predictBatch:async(urls:string[])=>(await client.post<BatchResponse>("/predict/batch",{urls})).data,
 history:async(params:{page?:number;page_size?:number;label?:string;q?:string}={})=>(await client.get<HistoryPage>("/history",{params})).data,
 analytics:async(days=30)=>(await client.get<Analytics>("/analytics",{params:{days}})).data,
 clearHistory:async()=>(await client.delete<{deleted:number}>("/history")).data,
 exportHistory:async()=>(await client.get<Blob>("/history/export.csv",{responseType:"blob"})).data,
 generateReport:async(scan_id:number,url:string)=>(await client.post<ReportMetadata>("/reports/generate",{scan_id,url},{timeout:120000})).data,
 reports:async()=>(await client.get<ReportPage>("/reports")).data,
 report:async(id:string)=>(await client.get<ReportMetadata>(`/reports/${id}`)).data,
 reportPreview:async(id:string)=>(await client.get<Blob>(`/reports/${id}/preview`,{responseType:"blob"})).data,
 downloadReport:async(id:string)=>(await client.get<Blob>(`/reports/${id}/download`,{responseType:"blob"})).data,
};
export function errorMessage(error:unknown){if(axios.isAxiosError(error))return error.response?.data?.detail||"The local API could not complete this request.";return "Something went wrong. Please retry."}
