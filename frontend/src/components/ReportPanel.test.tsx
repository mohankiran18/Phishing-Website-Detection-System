import {afterEach,beforeEach,describe,expect,it,vi} from "vitest";
import {cleanup,fireEvent,render,screen,waitFor} from "@testing-library/react";
import ReportPanel from "./ReportPanel";
import ReportLibrary from "./ReportLibrary";

const mocks=vi.hoisted(()=>({
  generateReport:vi.fn(),reports:vi.fn(),reportPreview:vi.fn(),downloadReport:vi.fn(),
}));
vi.mock("../services/api",()=>({api:mocks,errorMessage:()=>"Mock report request failed."}));

const metadata={report_id:"a".repeat(32),scan_id:12,url_display:"https://example.test/[path and query omitted]",prediction:"phishing" as const,ai_status:"unavailable" as const,created_at:"2026-11-13T10:00:00Z",preview_url:"/api/reports/preview",download_url:"/api/reports/download"};

beforeEach(()=>{
  Object.defineProperty(URL,"createObjectURL",{configurable:true,value:vi.fn(()=>"blob:pdf-preview")});
  Object.defineProperty(URL,"revokeObjectURL",{configurable:true,value:vi.fn()});
  mocks.reportPreview.mockResolvedValue(new Blob(["%PDF-mock"],{type:"application/pdf"}));
  mocks.downloadReport.mockResolvedValue(new Blob(["%PDF-mock"],{type:"application/pdf"}));
  vi.spyOn(HTMLAnchorElement.prototype,"click").mockImplementation(()=>{});
});
afterEach(()=>cleanup());

describe("report generation panel",()=>{
  it("generates from the scanned URL, shows progress, previews, reports fallback status and downloads",async()=>{
    let resolve!: (value:typeof metadata)=>void;
    mocks.generateReport.mockReturnValue(new Promise<typeof metadata>(done=>{resolve=done;}));
    render(<ReportPanel scanId={12} url="https://example.test/login?token=secret"/>);
    fireEvent.click(screen.getByRole("button",{name:/generate pdf report/i}));
    expect(screen.getByRole("status")).toHaveTextContent(/building a pdf from the saved model analysis/i);
    expect(screen.getByRole("button",{name:/generating report/i})).toBeDisabled();
    expect(mocks.generateReport).toHaveBeenCalledWith(12,"https://example.test/login?token=secret");
    resolve(metadata);
    expect(await screen.findByTitle("Generated phishing security report preview")).toHaveAttribute("src","blob:pdf-preview");
    expect(screen.getAllByText(/unavailable/i).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole("button",{name:/download pdf/i}));
    await waitFor(()=>expect(mocks.downloadReport).toHaveBeenCalledWith(metadata.report_id));
    expect(HTMLAnchorElement.prototype.click).toHaveBeenCalledOnce();
  });

  it("shows an error and allows retry after report generation fails",async()=>{
    mocks.generateReport.mockRejectedValueOnce(new Error("network"));
    render(<ReportPanel scanId={12} url="https://example.test"/>);
    fireEvent.click(screen.getByRole("button",{name:/generate pdf report/i}));
    expect(await screen.findByRole("alert")).toHaveTextContent("Mock report request failed.");
    mocks.generateReport.mockResolvedValueOnce(metadata);
    fireEvent.click(screen.getByRole("button",{name:"Retry"}));
    expect((await screen.findAllByText(/unavailable/i)).length).toBeGreaterThan(0);
  });

  it("offers a regenerate action for an existing report",async()=>{
    const replacement={...metadata,report_id:"c".repeat(32)};
    mocks.generateReport.mockResolvedValueOnce(metadata).mockResolvedValueOnce(replacement);
    render(<ReportPanel scanId={12} url="https://example.test"/>);
    fireEvent.click(screen.getByRole("button",{name:/generate pdf report/i}));
    await screen.findByTitle("Generated phishing security report preview");
    fireEvent.click(screen.getByRole("button",{name:/regenerate pdf report/i}));
    await waitFor(()=>expect(mocks.generateReport).toHaveBeenCalledTimes(2));
    await waitFor(()=>expect(screen.getByText(/Report c{8}/)).toBeInTheDocument());
  });
});

describe("report history",()=>{
  it("lists, previews, and downloads a saved report",async()=>{
    mocks.reports.mockResolvedValue({items:[metadata],page:1,page_size:20,total:1});
    render(<ReportLibrary/>);
    expect(await screen.findByText(metadata.url_display)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button",{name:/view/i}));
    expect(await screen.findByTitle("Saved security report preview")).toHaveAttribute("src","blob:pdf-preview");
    fireEvent.click(screen.getByRole("button",{name:/download/i}));
    await waitFor(()=>expect(mocks.downloadReport).toHaveBeenCalledWith(metadata.report_id));
    expect(HTMLAnchorElement.prototype.click).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByRole("button",{name:/close/i}));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
