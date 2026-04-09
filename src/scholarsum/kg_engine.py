from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import tiktoken

from .config import ScholarSumSettings
from .llm import OpenAICompatClient


ENTITY_TYPES = [
    "background",
    "objective",
    "task",
    "method",
    "dataset",
    "metric",
    "result",
    "limitation",
    "contribution",
]


KG_EXTRACTION_PROMPT = """You extract a lightweight knowledge graph from a scientific paper chunk for summarization.

Entity types:
background, objective, task, method, dataset, metric, result, limitation, contribution

Instructions:
1. Identify up to 12 salient entities from the chunk.
2. Use concise canonical names grounded in the chunk text.
3. Write entity descriptions that help later abstractive summarization.
4. Identify explicit relations among the extracted entities.
5. Return valid JSON only with the following schema:
{
  "entities": [
    {"name": "...", "type": "...", "description": "..."}
  ],
  "relations": [
    {"source": "...", "target": "...", "relation": "...", "description": "..."}
  ]
}

Chunk:
{chunk}
"""


COMMUNITY_REPORT_PROMPT = """You are summarizing one semantic subgraph of a scientific paper.

Write a short community report that explains the main topic covered by this subgraph, the important entities, and the strongest factual links among them. Focus on information useful for abstract writing.

Subgraph summary material:
{community_material}
"""


GLOBAL_SYNTHESIS_PROMPT = """You are writing a scientific abstract from knowledge-graph community reports.

Write one single paragraph abstract that covers:
- background or problem setting
- objective
- method
- datasets or evaluation setting when supported
- main results
- implications or contributions

Be concise, academically styled, and faithful to the reports.

Community reports:
{community_reports}

Task:
{task}
"""


THINK_SYNTHESIS_PROMPT = """You are refining a scientific abstract using structured knowledge graph evidence.

Draft or task:
{task}

Global community evidence:
{global_context}

Detailed local evidence:
{local_context}

Write one single paragraph abstract that keeps the narrative coherent while adding grounded factual details.
"""


JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


def _safe_json_loads(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = JSON_BLOCK_PATTERN.search(text)
        if match:
            return json.loads(match.group(0))
    return {"entities": [], "relations": []}


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()


def _dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def _cosine_similarity(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    vector_norm = np.linalg.norm(vector)
    matrix_norm = np.linalg.norm(matrix, axis=1)
    denom = np.maximum(vector_norm * matrix_norm, 1e-12)
    return (matrix @ vector) / denom


@dataclass(slots=True)
class KGChunk:
    chunk_id: str
    text: str
    order: int


@dataclass(slots=True)
class KGEntity:
    node_id: str
    name: str
    entity_type: str
    descriptions: list[str] = field(default_factory=list)
    chunk_ids: set[str] = field(default_factory=set)

    def merged_description(self) -> str:
        return " ".join(_dedupe_preserve_order(self.descriptions))


@dataclass(slots=True)
class KGRelation:
    source_id: str
    target_id: str
    relation: str
    descriptions: list[str] = field(default_factory=list)
    chunk_ids: set[str] = field(default_factory=set)

    def merged_description(self) -> str:
        return " ".join(_dedupe_preserve_order(self.descriptions))


@dataclass(slots=True)
class KGCommunity:
    community_id: str
    node_ids: list[str]
    report: str
    chunk_ids: list[str]
    embedding: np.ndarray | None = None


class LightweightKGEngine:
    def __init__(self, settings: ScholarSumSettings, llm_client: OpenAICompatClient) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.working_dir = Path(settings.working_dir)
        self.graph = nx.Graph()
        self.chunks: list[KGChunk] = []
        self.entities: dict[str, KGEntity] = {}
        self.relations: dict[tuple[str, str, str], KGRelation] = {}
        self.communities: list[KGCommunity] = []
        self.entity_matrix: np.ndarray | None = None
        self.entity_ids: list[str] = []

    def index_document(self, document: str) -> None:
        self._reset_state()
        self.chunks = self._chunk_document(document)
        self._extract_graph(self.chunks)
        self._detect_communities()
        self._generate_community_reports()
        self._build_entity_embeddings()

    def query(
        self,
        task: str,
        *,
        mode: str,
        retrieval_query: str | None = None,
        paper_title: str = "",
    ) -> str:
        if mode == "global":
            return self._global_query(task)
        if mode == "think":
            return self._think_query(task, retrieval_query=retrieval_query, paper_title=paper_title)
        raise ValueError(f"Unsupported mode: {mode}")

    def _reset_state(self) -> None:
        shutil.rmtree(self.working_dir, ignore_errors=True)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.graph = nx.Graph()
        self.chunks = []
        self.entities = {}
        self.relations = {}
        self.communities = []
        self.entity_matrix = None
        self.entity_ids = []

    def _chunk_document(self, document: str) -> list[KGChunk]:
        try:
            encoding = tiktoken.encoding_for_model(self.settings.model.tiktoken_model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", document) if part.strip()]
        if not paragraphs:
            paragraphs = [document.strip()]

        max_tokens = 900
        overlap_tokens = 120
        chunks: list[KGChunk] = []
        current_parts: list[str] = []
        current_tokens = 0

        def flush_chunk(order: int) -> None:
            nonlocal current_parts, current_tokens
            if not current_parts:
                return
            text = "\n\n".join(current_parts).strip()
            chunks.append(KGChunk(chunk_id=f"chunk_{order:04d}", text=text, order=order))
            if overlap_tokens <= 0:
                current_parts = []
                current_tokens = 0
                return

            overlap_parts: list[str] = []
            overlap_count = 0
            for paragraph in reversed(current_parts):
                paragraph_tokens = len(encoding.encode(paragraph))
                overlap_parts.insert(0, paragraph)
                overlap_count += paragraph_tokens
                if overlap_count >= overlap_tokens:
                    break
            current_parts = overlap_parts
            current_tokens = overlap_count

        order = 0
        for paragraph in paragraphs:
            paragraph_tokens = len(encoding.encode(paragraph))
            if paragraph_tokens > max_tokens:
                sentence_parts = [item.strip() for item in re.split(r"(?<=[.!?])\s+", paragraph) if item.strip()]
            else:
                sentence_parts = [paragraph]

            for piece in sentence_parts:
                piece_tokens = len(encoding.encode(piece))
                if current_parts and current_tokens + piece_tokens > max_tokens:
                    flush_chunk(order)
                    order += 1
                current_parts.append(piece)
                current_tokens += piece_tokens

        flush_chunk(order)
        return chunks

    def _extract_graph(self, chunks: list[KGChunk]) -> None:
        for chunk in chunks:
            response = self.llm_client.complete(
                KG_EXTRACTION_PROMPT.format(chunk=chunk.text),
                model=self.settings.model.graph_model,
                temperature=0.0,
                max_tokens=1400,
            )
            payload = _safe_json_loads(response)

            for entity in payload.get("entities", []):
                name = str(entity.get("name", "")).strip()
                entity_type = str(entity.get("type", "")).strip().lower()
                description = str(entity.get("description", "")).strip()
                if not name or entity_type not in ENTITY_TYPES:
                    continue
                node_id = f"{entity_type}:{_normalize_name(name)}"
                if node_id not in self.entities:
                    self.entities[node_id] = KGEntity(
                        node_id=node_id,
                        name=name,
                        entity_type=entity_type,
                    )
                self.entities[node_id].descriptions.append(description)
                self.entities[node_id].chunk_ids.add(chunk.chunk_id)

            name_index = {
                _normalize_name(entity.name): entity.node_id for entity in self.entities.values()
            }
            for relation in payload.get("relations", []):
                source_name = _normalize_name(str(relation.get("source", "")))
                target_name = _normalize_name(str(relation.get("target", "")))
                relation_name = str(relation.get("relation", "")).strip() or "related_to"
                description = str(relation.get("description", "")).strip()
                source_id = name_index.get(source_name)
                target_id = name_index.get(target_name)
                if not source_id or not target_id or source_id == target_id:
                    continue
                key = tuple(sorted((source_id, target_id)) + [relation_name])
                if key not in self.relations:
                    self.relations[key] = KGRelation(
                        source_id=key[0],
                        target_id=key[1],
                        relation=key[2],
                    )
                self.relations[key].descriptions.append(description)
                self.relations[key].chunk_ids.add(chunk.chunk_id)

        for entity in self.entities.values():
            self.graph.add_node(
                entity.node_id,
                name=entity.name,
                type=entity.entity_type,
                description=entity.merged_description(),
                chunk_ids=sorted(entity.chunk_ids),
            )

        for relation in self.relations.values():
            self.graph.add_edge(
                relation.source_id,
                relation.target_id,
                relation=relation.relation,
                description=relation.merged_description(),
                chunk_ids=sorted(relation.chunk_ids),
                weight=max(1, len(relation.chunk_ids)),
            )

    def _detect_communities(self) -> None:
        if not self.graph.nodes:
            self.communities = []
            return

        groups: list[list[str]] = []
        try:
            if self.graph.number_of_edges() > 0:
                from graspologic.partition import hierarchical_leiden

                community_mapping = hierarchical_leiden(
                    self.graph,
                    max_cluster_size=10,
                    random_seed=0xDEADBEEF,
                )
                grouped: dict[str, list[str]] = defaultdict(list)
                for partition in community_mapping:
                    grouped[str(partition.cluster)].append(str(partition.node))
                groups = list(grouped.values())
        except Exception:
            groups = []

        if not groups:
            if self.graph.number_of_edges() > 0:
                try:
                    communities = nx.community.greedy_modularity_communities(self.graph)
                    groups = [sorted(list(group)) for group in communities]
                except Exception:
                    groups = []
            if not groups:
                groups = [sorted(list(component)) for component in nx.connected_components(self.graph)]

        if not groups:
            groups = [[node_id] for node_id in self.graph.nodes]

        self.communities = [
            KGCommunity(
                community_id=f"community_{index:03d}",
                node_ids=sorted(group),
                report="",
                chunk_ids=[],
            )
            for index, group in enumerate(groups)
        ]

    def _generate_community_reports(self) -> None:
        for community in self.communities:
            chunk_ids: set[str] = set()
            node_lines: list[str] = []
            edge_lines: list[str] = []

            for node_id in community.node_ids:
                node = self.graph.nodes[node_id]
                chunk_ids.update(node.get("chunk_ids", []))
                node_lines.append(
                    f"- {node['name']} [{node['type']}]: {node.get('description', '')}"
                )

            for source_id, target_id, edge in self.graph.subgraph(community.node_ids).edges(data=True):
                chunk_ids.update(edge.get("chunk_ids", []))
                source_name = self.graph.nodes[source_id]["name"]
                target_name = self.graph.nodes[target_id]["name"]
                edge_lines.append(
                    f"- {source_name} --{edge.get('relation', 'related_to')}--> {target_name}: {edge.get('description', '')}"
                )

            chunk_text_lines = []
            for chunk_id in sorted(chunk_ids)[:8]:
                chunk = next((item for item in self.chunks if item.chunk_id == chunk_id), None)
                if chunk is not None:
                    chunk_text_lines.append(f"[{chunk.chunk_id}] {chunk.text[:800]}")

            material = "\n".join(
                [
                    "Entities:",
                    *node_lines,
                    "Relations:",
                    *edge_lines,
                    "Supporting Chunks:",
                    *chunk_text_lines,
                ]
            )
            community.report = self.llm_client.complete(
                COMMUNITY_REPORT_PROMPT.format(community_material=material),
                model=self.settings.model.graph_model,
                temperature=0.2,
                max_tokens=600,
            ).strip()
            community.chunk_ids = sorted(chunk_ids)

    def _build_entity_embeddings(self) -> None:
        if not self.entities:
            self.entity_matrix = None
            self.entity_ids = []
            return
        self.entity_ids = list(self.entities.keys())
        texts = [
            f"{self.entities[node_id].name}. {self.entities[node_id].entity_type}. {self.entities[node_id].merged_description()}"
            for node_id in self.entity_ids
        ]
        self.entity_matrix = self.llm_client.embed(
            texts,
            model=self.settings.model.embedding_model,
        )

        if self.communities:
            community_embeddings = self.llm_client.embed(
                [community.report for community in self.communities],
                model=self.settings.model.embedding_model,
            )
            for community, embedding in zip(self.communities, community_embeddings, strict=False):
                community.embedding = embedding

    def _global_query(self, task: str) -> str:
        reports = sorted(self.communities, key=lambda item: len(item.chunk_ids), reverse=True)
        report_text = "\n\n".join(
            f"[{community.community_id}] {community.report}" for community in reports[:8]
        )
        return self.llm_client.complete(
            GLOBAL_SYNTHESIS_PROMPT.format(
                community_reports=report_text or "No community reports available.",
                task=task,
            ),
            model=self.settings.model.graph_model,
            temperature=self.settings.model.temperature,
        )

    def _think_query(
        self,
        task: str,
        *,
        retrieval_query: str | None = None,
        paper_title: str = "",
    ) -> str:
        query_text = retrieval_query or task
        if paper_title:
            query_text = f"{paper_title}\n{query_text}"

        global_context = self._build_global_context(query_text)
        local_context = self._build_local_context(query_text)
        return self.llm_client.complete(
            THINK_SYNTHESIS_PROMPT.format(
                task=task,
                global_context=global_context,
                local_context=local_context,
            ),
            model=self.settings.model.graph_model,
            temperature=self.settings.model.temperature,
        )

    def _build_global_context(self, query_text: str) -> str:
        if not self.communities:
            return "No global community evidence available."

        query_embedding = self.llm_client.embed([query_text], model=self.settings.model.embedding_model)[0]
        scored: list[tuple[float, KGCommunity]] = []
        for community in self.communities:
            if community.embedding is None:
                continue
            similarity = float(_cosine_similarity(query_embedding, np.vstack([community.embedding]))[0])
            scored.append((similarity, community))

        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            scored = [(0.0, community) for community in self.communities]

        return "\n\n".join(
            f"[Score {score:.4f}] {community.report}" for score, community in scored[:6]
        )

    def _build_local_context(self, query_text: str) -> str:
        if self.entity_matrix is None or not self.entity_ids:
            return "No local entity evidence available."

        query_embedding = self.llm_client.embed([query_text], model=self.settings.model.embedding_model)[0]
        scores = _cosine_similarity(query_embedding, self.entity_matrix)
        top_indices = np.argsort(scores)[::-1][: self.settings.entity_top_k]

        selected_nodes = [self.entity_ids[index] for index in top_indices if scores[index] > 0]
        if not selected_nodes:
            selected_nodes = self.entity_ids[: min(len(self.entity_ids), self.settings.entity_top_k)]

        entity_lines: list[str] = []
        relation_lines: list[str] = []
        chunk_ids: set[str] = set()
        selected_set = set(selected_nodes)

        for node_id in selected_nodes:
            node = self.graph.nodes[node_id]
            entity_lines.append(
                f"- {node['name']} [{node['type']}]: {node.get('description', '')}"
            )
            chunk_ids.update(node.get("chunk_ids", []))

        for source_id, target_id, edge in self.graph.edges(data=True):
            if source_id in selected_set or target_id in selected_set:
                source_name = self.graph.nodes[source_id]["name"]
                target_name = self.graph.nodes[target_id]["name"]
                relation_lines.append(
                    f"- {source_name} --{edge.get('relation', 'related_to')}--> {target_name}: {edge.get('description', '')}"
                )
                chunk_ids.update(edge.get("chunk_ids", []))

        chunk_lines = []
        for chunk_id in sorted(chunk_ids)[:10]:
            chunk = next((item for item in self.chunks if item.chunk_id == chunk_id), None)
            if chunk is not None:
                chunk_lines.append(f"[{chunk.chunk_id}] {chunk.text[:900]}")

        return "\n".join(
            [
                "Entities:",
                *entity_lines,
                "Relations:",
                *relation_lines,
                "Source Chunks:",
                *chunk_lines,
            ]
        )
