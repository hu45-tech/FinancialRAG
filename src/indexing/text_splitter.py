import json
import tiktoken
import re
from pathlib import Path
from typing import List, Dict, Optional, Callable, Any
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - compatibility with older LangChain installs
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.indexing.index_metadata import build_chunk_index_metadata

class TextSplitter():
    def __init__(self, contextualizer: Optional[Callable[[Dict[str, Any]], str]] = None):
        self.contextualizer = contextualizer

    def _get_serialized_tables_by_page(self, tables: List[Dict]) -> Dict[int, List[Dict]]:
        """Group serialized tables by page number"""
        tables_by_page = {}
        for table in tables:
            if 'serialized' not in table:
                continue
                
            page = table['page']
            if page not in tables_by_page:
                tables_by_page[page] = []
            
            table_text = "\n".join(
                block["information_block"] 
                for block in table["serialized"]["information_blocks"]
            )
            table_topic = self._extract_table_topic(table)
            year_range = self._extract_year_range(table.get("markdown", "") + "\n" + table_text)
            unit = self._extract_unit(table.get("markdown", "") + "\n" + table_text)
            primary_metrics = table["serialized"].get("subject_core_entities_list", [])
            
            tables_by_page[page].append({
                "page": page,
                "text": table_text,
                "table_id": table["table_id"],
                "length_tokens": self.count_tokens(table_text),
                "table_topic": table_topic,
                "year_range": year_range,
                "unit": unit,
                "primary_metrics": primary_metrics,
            })
            
        return tables_by_page

    def _split_report(self, file_content: Dict[str, any], serialized_tables_report_path: Optional[Path] = None) -> Dict[str, any]:
        """Split report into chunks, preserving markdown tables in content and optionally including serialized tables."""
        chunks = []
        chunk_id = 0
        
        tables_by_page = {}
        if serialized_tables_report_path is not None:
            with open(serialized_tables_report_path, 'r', encoding='utf-8') as f:
                parsed_report = json.load(f)
            tables_by_page = self._get_serialized_tables_by_page(parsed_report.get('tables', []))
        
        for page in file_content['content']['pages']:
            page_chunks = self._split_page(page)
            for chunk in page_chunks:
                chunk['id'] = chunk_id
                chunk['type'] = 'content'
                self._add_contextual_fields(
                    chunk,
                    file_content=file_content,
                    page=page,
                    chunk_type='content',
                )
                chunk_id += 1
                chunks.append(chunk)
            
            if tables_by_page and page['page'] in tables_by_page:
                for table in tables_by_page[page['page']]:
                    table['id'] = chunk_id
                    table['type'] = 'serialized_table'
                    self._add_contextual_fields(
                        table,
                        file_content=file_content,
                        page=page,
                        chunk_type='serialized_table',
                    )
                    chunk_id += 1
                    chunks.append(table)
        
        file_content['content']['chunks'] = chunks
        file_content['content']['index_metadata'] = build_chunk_index_metadata()
        return file_content

    def _add_contextual_fields(self, chunk: Dict[str, Any], file_content: Dict[str, Any], page: Dict[str, Any], chunk_type: str) -> None:
        nearest_heading = self._extract_nearest_heading(page.get("text", ""), chunk.get("text", ""))
        chunk["nearest_heading"] = nearest_heading

        context = {
            "chunk_type": chunk_type,
            "company_name": file_content.get("metainfo", {}).get("company_name", ""),
            "report_year": self._extract_report_year(page.get("text", "")),
            "page": page.get("page"),
            "page_text": page.get("text", ""),
            "nearest_heading": nearest_heading,
            "chunk_text": chunk.get("text", ""),
        }

        if chunk_type == "serialized_table":
            primary_metrics = chunk.get("primary_metrics", [])
            context.update({
                "table_id": chunk.get("table_id"),
                "table_topic": chunk.get("table_topic", ""),
                "year_range": chunk.get("year_range", ""),
                "unit": chunk.get("unit", ""),
                "primary_metrics": ", ".join(primary_metrics) if isinstance(primary_metrics, list) else primary_metrics,
            })

        contextual_description = self.contextualizer(context) if self.contextualizer else ""
        chunk["contextual_description"] = contextual_description
        chunk["contextualized_text"] = f"{contextual_description}\n\n{chunk['text']}" if contextual_description else chunk["text"]

    def _extract_nearest_heading(self, page_text: str, chunk_text: str) -> str:
        heading = ""
        chunk_pos = page_text.find(chunk_text[:50]) if chunk_text else -1
        relevant_text = page_text[:chunk_pos] if chunk_pos >= 0 else page_text
        for line in relevant_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
        if not heading:
            for line in page_text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    heading = stripped.lstrip("#").strip()
                    break
        return heading

    def _extract_report_year(self, text: str) -> str:
        match = re.search(r"\b(20\d{2}|19\d{2})\b", text)
        return match.group(1) if match else ""

    def _extract_table_topic(self, table: Dict[str, Any]) -> str:
        markdown = table.get("markdown", "")
        for line in markdown.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("|"):
                return stripped
        return ""

    def _extract_year_range(self, text: str) -> str:
        years = re.findall(r"\b(20\d{2}|19\d{2})\b", text)
        if not years:
            return ""
        unique_years = sorted(set(years))
        if len(unique_years) == 1:
            return unique_years[0]
        return f"{unique_years[0]}-{unique_years[-1]}"

    def _extract_unit(self, text: str) -> str:
        lowered = text.lower()
        if "usd" in lowered or "$" in text:
            return "USD"
        if "eur" in lowered or "euro" in lowered:
            return "EUR"
        if "gbp" in lowered or "pound" in lowered:
            return "GBP"
        return ""

    def count_tokens(self, string: str, encoding_name="o200k_base"):
        try:
            encoding = tiktoken.get_encoding(encoding_name)
            return len(encoding.encode(string))
        except Exception:
            # Keep indexing/tests usable in offline environments where tiktoken
            # would otherwise download encoder files on first use.
            return max(1, len(string) // 4) if string else 0

    def _split_page(self, page: Dict[str, any], chunk_size: int = 300, chunk_overlap: int = 50) -> List[Dict[str, any]]:
        """Split page text into chunks. The original text includes markdown tables."""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = text_splitter.split_text(page['text'])
        chunks_with_meta = []
        for chunk in chunks:
            chunks_with_meta.append({
                "page": page['page'],
                "length_tokens": self.count_tokens(chunk),
                "text": chunk
            })
        return chunks_with_meta

    def split_all_reports(self, all_report_dir: Path, output_dir: Path, serialized_tables_dir: Optional[Path] = None):

        all_report_paths = list(all_report_dir.glob("*.json"))
        
        for report_path in all_report_paths:
            serialized_tables_path = None
            if serialized_tables_dir is not None:
                serialized_tables_path = serialized_tables_dir / report_path.name
                if not serialized_tables_path.exists():
                    print(f"Warning: Could not find serialized tables report for {report_path.name}")
                
            with open(report_path, 'r', encoding='utf-8') as file:
                report_data = json.load(file)
                
            try:
                updated_report = self._split_report(report_data, serialized_tables_path)
                output_dir.mkdir(parents=True, exist_ok=True)
                
                with open(output_dir / report_path.name, 'w', encoding='utf-8') as file:
                    json.dump(updated_report, file, indent=2, ensure_ascii=False)
            except Exception as err:
                print(f"Error splitting {report_path.name}: {err}")
                
        print(f"Split {len(all_report_paths)} files")
