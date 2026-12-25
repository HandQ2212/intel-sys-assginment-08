# Assignment 07: Cơ sở tri thức, Kiến trúc RAG và Triển khai với AI Agent
# Assignment 08: Cơ sở tri thức, Kiến trúc RAG và Triển khai với AI Agent
> **Học phần:** Phát triển các hệ thống thông minh (Intelligent Systems)  
> **Giảng viên hướng dẫn:** PGS.TS. Trần Đình Quế  
> **Sinh viên thực hiện:** Nguyễn Nam Hải  
> **Mã sinh viên:** B23DCCN277 &bull; **Lớp:** D23CTPM01 &bull; **Nhóm học phần:** CT01  
> **Mã nguồn dự án (GitHub):** [https://github.com/HandQ2212/intel-sys-assginment-08.git](https://github.com/HandQ2212/intel-sys-assginment-08.git)  
> **Báo cáo PDF chính thức:** [`report/tieuluan_CT01_04_hainn_A08.pdf`](report/tieuluan_CT01_04_hainn_A08.pdf)  
> **Báo cáo Markdown chi tiết:** [`BAO_CAO_CHI_TIET.md`](BAO_CAO_CHI_TIET.md)

---

## 🌟 CÁC TÍNH NĂNG NỔI BẬT ĐÃ TRIỂN KHAI

1. **Medical AI Agent (Lâm sàng Đái tháo đường Type 2):**
   - Tích hợp chuẩn bảo mật HIPAA (Khử nhận dạng thông tin cá nhân PII/PHI).
   - Tra cứu hồ sơ bệnh án điện tử (EHR Retriever) lấy chỉ số cận lâm sàng: $\text{eGFR}$, $\text{HbA1c}$, $\text{UACR}$ (vi đạm niệu), $\text{BMI}$.
   - Duyệt Knowledge Graph Y khoa (Triples & Ontology) xác định quy tắc an toàn: Không ngừng Metformin khi $\text{eGFR} \ge 45$.
   - Clinical RAG vào hướng dẫn điều trị chuẩn **ADA Standards of Care 2024** và **Bộ Y tế Việt Nam**.
   - **Zero-Hallucination Guardrail:** Kiểm chứng chéo chống chỉ định và cơ sở chứng cứ trước khi sinh câu trả lời.
   - Định lượng chất lượng tự động qua **RAGAS** (Faithfulness, Context Relevance, Answer Relevance).

2. **Financial Multi-Agent System (Phân tích Chứng khoán 5 năm):**
   - **NewsSentimentAgent:** Quét tin tức, tính toán sentiment score, nhận diện xúc tác chiến lược (AI Factory NVIDIA, Bách Hóa Xanh hòa vốn).
   - **TechnicalQuantAgent:** Phân tích chuỗi thời gian thực tế từ file `HOSE_DLY_VNINDEX30.csv`, tính đường MA20, MA50, RSI(14) và độ biến động thị trường.
   - **FundamentalRAGAgent:** Kết hợp **Tabular-RAG** truy vấn bảng BCTC 5 năm (Doanh thu, Lợi nhuận, EPS, P/E) chính xác 100% số học, kết hợp **Text-RAG** đọc thuyết minh BCTC để giải mã hiện tượng P/E 372x của MWG năm 2023.
   - **InvestmentOrchestratorAgent:** Phản biện đa chiều, tổng hợp khuyến nghị đầu tư danh mục.

3. **Knowledge Graph Interactive Explorer:**
   - Trực quan hóa tương tác đồ thị mạng lưới bằng thư viện **Vis-Network**.
   - Hỗ trợ chuyển đổi giữa **Diabetes Medical Ontology** và **Financial Stocks KG**.

4. **Benchmarking Toàn diện:**
   - Bảng đối chuẩn định lượng 7 tiêu chí cốt lõi giữa **Standard RAG (Naive)** và **Agentic RAG + Knowledge Graph**.

---

## 📂 CẤU TRÚC THƯ MỤC DỰ ÁN

```bash
intel-sys-assignment-08/
├── data/
│   ├── diabetes.csv                    # Dataset Pima Indians Diabetes
│   ├── HOSE_DLY_VNINDEX30.csv          # Dataset chuỗi thời gian VNINDEX30 HOSE
│   ├── AMZN.csv                        # Dataset giá cổ phiếu Amazon
│   ├── gold_price.csv                  # Dataset giá vàng
│   ├── medical_guidelines.json         # Hướng dẫn lâm sàng ADA 2024 & Hồ sơ EHR
│   └── financial_reports.json          # Báo cáo tài chính 5 năm của FPT & MWG
├── src/
│   ├── core_knowledge_graph.py         # Triples, Diabetes & Financial Ontology, Multi-hop Traversal
│   ├── core_vector_store.py            # Cosine, Euclidean, Dot Product, HNSW ANN, BM25, RRF Hybrid
│   ├── core_rag.py                     # Query Rewriting, HyDE, Re-ranking, Compression, RAGAS Evaluator
│   ├── medical_agent.py                # ReAct Medical Agent, HIPAA, EHR, Guardrail
│   ├── financial_agent.py              # Multi-Agent: News, Quant, Fundamental Tabular RAG, Orchestrator
│   └── api.py                          # FastAPI RESTful Server & API Endpoints
├── static/
│   └── index.html                      # Interactive Web Dashboard (Tailwind, Vis-Network, Chart.js)
├── report/
│   ├── main.tex                        # LaTeX Source Báo cáo học thuật chuẩn PTIT (24 trang)
│   ├── tieuluan_CT01_04_hainn_A08.pdf  # File PDF báo cáo chính thức đã biên dịch
│   └── figures/
│       └── logo_ptit.png               # Logo Học viện PTIT
├── BAO_CAO_CHI_TIET.md                 # Toàn văn báo cáo dạng Markdown
├── requirements.txt                    # Các thư viện phụ thuộc Python
└── README.md                           # Hướng dẫn sử dụng dự án
```

---

## 🚀 HƯỚNG DẪN KHỞI CHẠY ỨNG DỤNG WEB DEMO

### 1. Cài đặt các thư viện cần thiết
```bash
pip install -r requirements.txt
```

### 2. Khởi chạy Web Server FastAPI
```bash
PYTHONPATH=src python3 -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Trải nghiệm trên trình duyệt
Truy cập: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Tab 1: AI Agent Y Tế:** Bấm *"Chạy Kịch Bản Mẫu"* để xem tiến trình ReAct Reasoning, tra cứu EHR và bản khuyến nghị lâm sàng phác đồ tiểu đường.
- **Tab 2: Multi-Agent Tài Chính:** Chọn FPT so với MWG, bấm *"Phân Tích P/E 5 Năm"* để xem biểu đồ Chart.js và báo cáo điều phối từ 4 Agent.
- **Tab 3: Knowledge Graph:** Xem đồ thị mạng lưới tương tác động của Diabetes Ontology và Financial KG.
- **Tab 4: Benchmarking:** Xem bảng so sánh định lượng giữa Standard RAG vs Agentic RAG.

---

## 📄 BIÊN DỊCH BÁO CÁO LATEX SANG PDF

Để biên dịch lại báo cáo PDF từ mã nguồn LaTeX:
```bash
cd report
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
File PDF đầu ra được lưu tại `report/main.pdf` hoặc `report/tieuluan_CT01_04_hainn_A08.pdf`.
