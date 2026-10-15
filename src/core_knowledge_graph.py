"""
Core Knowledge Graph Engine
Quản lý cấu trúc bộ ba (Triples: Subject, Predicate, Object), Ontology Y tế và Tài chính,
hỗ trợ duyệt đồ thị đa bước (Multi-hop Graph Traversal) và GraphRAG.
"""

from typing import List, Dict, Any, Tuple
import networkx as nx
import json

class KnowledgeGraphEngine:
    def __init__(self, name: str = "Generic_KG"):
        self.name = name
        self.graph = nx.MultiDiGraph()
        self.triples: List[Tuple[str, str, str]] = []

    def add_triple(self, subject: str, predicate: str, obj: str, metadata: Dict[str, Any] = None):
        """Thêm bộ ba <Subject, Predicate, Object> vào đồ thị."""
        meta = metadata or {}
        self.graph.add_node(subject, label=subject)
        self.graph.add_node(obj, label=obj)
        self.graph.add_edge(subject, obj, key=predicate, relation=predicate, **meta)
        self.triples.append((subject, predicate, obj))

    def query_relations(self, subject: str = None, predicate: str = None, obj: str = None) -> List[Dict[str, Any]]:
        """Truy vấn các cạnh thỏa mãn điều kiện bộ ba."""
        results = []
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            if subject and u.lower() != subject.lower():
                continue
            if predicate and k.lower() != predicate.lower():
                continue
            if obj and v.lower() != obj.lower():
                continue
            results.append({
                "subject": u,
                "predicate": k,
                "object": v,
                "attributes": data
            })
        return results

    def multi_hop_traversal(self, start_node: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """Duyệt đồ thị đa bước từ nút xuất phát để tìm các quan hệ liên đới (Multi-hop reasoning)."""
        if start_node not in self.graph:
            # Tìm node gần đúng không phân biệt hoa thường
            matched = [n for n in self.graph.nodes if n.lower() == start_node.lower()]
            if not matched:
                return []
            start_node = matched[0]

        visited = set()
        paths = []

        def dfs(current: str, depth: int, current_path: List[Dict[str, Any]]):
            if depth >= max_depth:
                return
            visited.add(current)
            for neighbor in self.graph.neighbors(current):
                edge_data_dict = self.graph.get_edge_data(current, neighbor)
                for key, edge_data in edge_data_dict.items():
                    step = {
                        "from": current,
                        "relation": edge_data.get("relation", key),
                        "to": neighbor,
                        "depth": depth + 1
                    }
                    paths.append(step)
                    if neighbor not in visited:
                        dfs(neighbor, depth + 1, current_path + [step])

        dfs(start_node, 0, [])
        return paths

    def to_visualization_json(self) -> Dict[str, Any]:
        """Xuất dữ liệu cho thư viện vẽ đồ thị web (Vis.js / Cytoscape)."""
        nodes = []
        node_ids = set()
        for n, data in self.graph.nodes(data=True):
            node_type = data.get("type", "Entity")
            nodes.append({
                "id": n,
                "label": n,
                "group": node_type,
                "title": f"Type: {node_type}"
            })
            node_ids.add(n)

        edges = []
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            edges.append({
                "from": u,
                "to": v,
                "label": data.get("relation", k),
                "arrows": "to"
            })
        return {"nodes": nodes, "edges": edges}


def build_diabetes_kg() -> KnowledgeGraphEngine:
    """Xây dựng Knowledge Graph Y khoa chuyên sâu về Đái tháo đường (Diabetes Ontology)."""
    kg = KnowledgeGraphEngine(name="Diabetes_Medical_KG")

    # Phân loại bệnh
    diseases = [
        ("Type 2 Diabetes Mellitus", "Disease"),
        ("Type 1 Diabetes Mellitus", "Disease"),
        ("Gestational Diabetes Mellitus", "Disease")
    ]
    for d, t in diseases:
        kg.graph.add_node(d, type=t)

    # Các nhóm thuốc & hoạt chất chính
    meds = [
        ("Metformin", "Biguanide", "First-line oral antidiabetic"),
        ("Empagliflozin", "SGLT2_Inhibitor", "Cardio-renal protective"),
        ("Dapagliflozin", "SGLT2_Inhibitor", "Cardio-renal protective"),
        ("Semaglutide", "GLP1_Receptor_Agonist", "High potency glycemic control & weight loss"),
        ("Liraglutide", "GLP1_Receptor_Agonist", "CVD risk reduction"),
        ("Sitagliptin", "DPP4_Inhibitor", "Weight neutral, low hypoglycemia risk"),
        ("Glimepiride", "Sulfonylurea", "Insulin secretagogue, low cost"),
        ("Insulin Glargine", "Basal_Insulin", "Long-acting insulin")
    ]
    for m, t, desc in meds:
        kg.graph.add_node(m, type="Medication", drug_class=t, description=desc)

    # Chỉ số sinh học & Biến chứng
    biomarkers = [
        ("HbA1c > 8.0%", "Biomarker", "Suboptimal glycemic control"),
        ("HbA1c < 7.0%", "Biomarker", "General glycemic target"),
        ("eGFR < 30 mL/min/1.73m2", "Biomarker", "Severe kidney impairment"),
        ("eGFR >= 45 mL/min/1.73m2", "Biomarker", "Safe renal threshold for Metformin"),
        ("ASCVD", "Complication", "Atherosclerotic Cardiovascular Disease"),
        ("Heart Failure", "Complication", "Cardiac ventricular dysfunction"),
        ("CKD", "Complication", "Chronic Kidney Disease / Microalbuminuria"),
        ("Overweight / Obesity", "RiskFactor", "BMI >= 25 kg/m2")
    ]
    for b, t, desc in biomarkers:
        kg.graph.add_node(b, type=t, description=desc)

    # Quan hệ bộ ba (Triples)
    triples = [
        # Phác đồ bậc 1
        ("Metformin", "FIRST_LINE_THERAPY_FOR", "Type 2 Diabetes Mellitus"),
        ("Metformin", "CONTRAINDICATED_IF", "eGFR < 30 mL/min/1.73m2"),
        ("Metformin", "SAFE_IF", "eGFR >= 45 mL/min/1.73m2"),
        
        # Chỉ định bậc 2 khi HbA1c > 8.0%
        ("Type 2 Diabetes Mellitus", "PRESENTS_WITH", "HbA1c > 8.0%"),
        ("HbA1c > 8.0%", "REQUIRES_INTERVENTION", "Step-up Dual Therapy"),
        
        # Lựa chọn dựa trên bệnh đồng mắc (Comorbidities)
        ("Step-up Dual Therapy", "RECOMMENDS_CLASS", "GLP1_Receptor_Agonist"),
        ("Step-up Dual Therapy", "RECOMMENDS_CLASS", "SGLT2_Inhibitor"),
        ("GLP1_Receptor_Agonist", "INCLUDES_DRUG", "Semaglutide"),
        ("GLP1_Receptor_Agonist", "INCLUDES_DRUG", "Liraglutide"),
        ("SGLT2_Inhibitor", "INCLUDES_DRUG", "Empagliflozin"),
        ("SGLT2_Inhibitor", "INCLUDES_DRUG", "Dapagliflozin"),
        
        ("Semaglutide", "INDICATED_FOR_COMORBIDITY", "Overweight / Obesity"),
        ("Semaglutide", "PROVEN_BENEFIT_IN", "ASCVD"),
        ("Empagliflozin", "PROVEN_BENEFIT_IN", "Heart Failure"),
        ("Empagliflozin", "PROVEN_BENEFIT_IN", "CKD"),
        ("Dapagliflozin", "PROVEN_BENEFIT_IN", "CKD"),
        
        # Tương tác & Phối hợp
        ("Metformin", "COMBINED_WITH", "Semaglutide"),
        ("Metformin", "COMBINED_WITH", "Empagliflozin"),
        ("Metformin", "COMBINED_WITH", "Dapagliflozin")
    ]

    for s, p, o in triples:
        kg.add_triple(s, p, o)

    return kg


def build_financial_kg() -> KnowledgeGraphEngine:
    """Xây dựng Financial Knowledge Graph (Mạng lưới cổ phiếu, ngành nghề, chỉ số P/E, BCTC)."""
    kg = KnowledgeGraphEngine(name="Financial_Stock_KG")

    # Thực thể Công ty
    kg.graph.add_node("FPT", type="Company", full_name="Công ty Cổ phần FPT", exchange="HOSE")
    kg.graph.add_node("MWG", type="Company", full_name="Công ty Cổ phần Đầu tư Thế Giới Di Động", exchange="HOSE")
    kg.graph.add_node("AMZN", type="Company", full_name="Amazon.com Inc.", exchange="NASDAQ")

    # Thực thể Ngành nghề
    kg.graph.add_node("IT_Services", type="Sector", name="Dịch vụ Công nghệ Thông tin")
    kg.graph.add_node("Consumer_Retail", type="Sector", name="Bán lẻ Tiêu dùng & Điện máy")
    kg.graph.add_node("E_Commerce", type="Sector", name="Thương mại Điện tử & Điện toán Đám mây")

    # Chỉ số định giá & Tài chính
    kg.graph.add_node("PE_Ratio", type="FinancialMetric", description="Price to Earnings Multiple")
    kg.graph.add_node("EPS", type="FinancialMetric", description="Earnings Per Share")
    kg.graph.add_node("Revenue_Growth", type="FinancialMetric", description="Doanh thu tăng trưởng")

    # Sự kiện / Động lực chiến lược
    kg.graph.add_node("AI_Factory_NVIDIA", type="StrategicEvent", description="Hợp tác xây dựng nhà máy AI quy mô lớn")
    kg.graph.add_node("Bach_Hoa_Xanh_Breakeven", type="StrategicEvent", description="Chuỗi Bách Hóa Xanh đạt điểm hòa vốn và có lãi")
    kg.graph.add_node("AWS_Cloud_Expansion", type="StrategicEvent", description="Mở rộng hạ tầng đám mây AI")

    # Thiết lập bộ ba (Triples)
    triples = [
        ("FPT", "BELONGS_TO_SECTOR", "IT_Services"),
        ("MWG", "BELONGS_TO_SECTOR", "Consumer_Retail"),
        ("AMZN", "BELONGS_TO_SECTOR", "E_Commerce"),
        
        ("FPT", "HAS_STRATEGIC_CATALYST", "AI_Factory_NVIDIA"),
        ("MWG", "HAS_STRATEGIC_CATALYST", "Bach_Hoa_Xanh_Breakeven"),
        ("AMZN", "HAS_STRATEGIC_CATALYST", "AWS_Cloud_Expansion"),

        ("FPT", "REPORTED_METRIC", "PE_Ratio"),
        ("MWG", "REPORTED_METRIC", "PE_Ratio"),
        ("FPT", "REPORTED_METRIC", "EPS"),
        ("MWG", "REPORTED_METRIC", "EPS"),

        ("AI_Factory_NVIDIA", "DRIVES_MULTIPLE", "PE_Ratio"),
        ("Bach_Hoa_Xanh_Breakeven", "RECOVERS_METRIC", "EPS")
    ]

    for s, p, o in triples:
        kg.add_triple(s, p, o)

    return kg

if __name__ == "__main__":
    med_kg = build_diabetes_kg()
    print(f"Medical KG initialized: {med_kg.graph.number_of_nodes()} nodes, {med_kg.graph.number_of_edges()} edges")
    hops = med_kg.multi_hop_traversal("Metformin", max_depth=2)
    print(f"Sample 2-hop paths from Metformin: {hops[:3]}")

    fin_kg = build_financial_kg()
    print(f"Financial KG initialized: {fin_kg.graph.number_of_nodes()} nodes, {fin_kg.graph.number_of_edges()} edges")
