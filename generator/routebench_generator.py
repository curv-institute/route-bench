#!/usr/bin/env python3
"""
ROUTE-Bench Synthetic Data Generator

Generates deterministic evaluation examples for routing-oriented unified task evaluation.
Each example requires integration of evidence from documents, memory, and optional tools.
"""

import argparse
import json
import random
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path


@dataclass
class ToolCall:
    tool: str
    args: str
    result: str


@dataclass
class Example:
    id: str
    context: str
    query: str
    answer: str
    evidence_docs: List[str]
    evidence_memory: List[str]
    tool_trace: List[Dict[str, str]]
    skill: str
    evidence_position: float


# Skill definitions with generation functions
SKILLS = [
    "arithmetic",
    "string_transform",
    "logical_entailment",
    "table_join",
    "date_arithmetic",
    "pattern_matching",
    "unit_conversion",
    "comparison"
]

# Tool definitions
TOOLS = {
    "calculator": {
        "description": "Performs arithmetic calculations. Usage: calculator(expression) -> result",
        "examples": ["calculator(23*47)", "calculator(156/4)", "calculator(sqrt(144))"]
    },
    "string_processor": {
        "description": "Performs string operations. Usage: string_processor(op, text) -> result",
        "examples": ["string_processor(reverse, hello)", "string_processor(upper, text)"]
    },
    "date_calculator": {
        "description": "Calculates dates. Usage: date_calculator(base_date, offset_days) -> result",
        "examples": ["date_calculator(2024-01-15, +30)", "date_calculator(2024-06-01, -7)"]
    },
    "unit_converter": {
        "description": "Converts units. Usage: unit_converter(value, from_unit, to_unit) -> result",
        "examples": ["unit_converter(100, cm, m)", "unit_converter(5, km, miles)"]
    }
}

# Names pool for synthetic data
FIRST_NAMES = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
               "Iris", "Jack", "Karen", "Leo", "Maria", "Nathan", "Olivia", "Paul",
               "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavier"]
LAST_NAMES = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
              "Davis", "Rodriguez", "Martinez", "Wilson", "Anderson", "Taylor", "Thomas"]
COMPANIES = ["Apex Corp", "Beta Industries", "Gamma Tech", "Delta Systems", "Epsilon Ltd",
             "Zeta Holdings", "Eta Solutions", "Theta Group", "Iota Partners", "Kappa Inc"]
PRODUCTS = ["Widget", "Gadget", "Module", "Component", "Unit", "Device", "System", "Tool"]
DEPARTMENTS = ["Engineering", "Sales", "Marketing", "Finance", "Operations", "HR", "Legal", "R&D"]


class RouteBenchGenerator:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)
        self.example_counter = 0

    def _make_id(self, skill: str) -> str:
        self.example_counter += 1
        return f"RB-{skill[:3].upper()}-{self.example_counter:05d}"

    def _hash_seed(self, *args) -> int:
        """Create deterministic sub-seed from arguments."""
        h = hashlib.md5(str(args).encode()).hexdigest()
        return int(h[:8], 16)

    def generate_documents(self, n_docs: int, evidence_doc_idx: int,
                          evidence_content: str, topic: str) -> Tuple[List[Dict], str]:
        """Generate a set of documents with evidence planted at specific position."""
        docs = []
        evidence_doc_id = None

        for i in range(n_docs):
            doc_id = f"D{i+1:03d}"
            if i == evidence_doc_idx:
                content = evidence_content
                evidence_doc_id = doc_id
            else:
                # Generate distractor document
                content = self._generate_distractor_doc(topic, i)
            docs.append({"id": doc_id, "content": content})

        return docs, evidence_doc_id

    def _generate_distractor_doc(self, topic: str, idx: int) -> str:
        """Generate a plausible but irrelevant document."""
        templates = [
            f"Report {idx}: The quarterly review for {self.rng.choice(DEPARTMENTS)} shows standard performance metrics.",
            f"Memo {idx}: {self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)} submitted the {topic} proposal last week.",
            f"Note {idx}: {self.rng.choice(COMPANIES)} announced changes to their {self.rng.choice(PRODUCTS)} line.",
            f"Update {idx}: The {self.rng.choice(DEPARTMENTS)} team completed their {self.rng.choice(PRODUCTS)} review.",
            f"Summary {idx}: Meeting notes from the {topic} discussion with {self.rng.choice(COMPANIES)}.",
        ]
        return self.rng.choice(templates)

    def generate_memory(self, n_rows: int, evidence_row_idx: int,
                       evidence_key: str, evidence_value: str) -> Tuple[List[Dict], str]:
        """Generate KV memory store with evidence at specific position."""
        memory = []
        evidence_mem_id = None

        for i in range(n_rows):
            mem_id = f"M{i+1:03d}"
            if i == evidence_row_idx:
                key = evidence_key
                value = evidence_value
                evidence_mem_id = mem_id
            else:
                key, value = self._generate_distractor_kv(i)
            memory.append({"id": mem_id, "key": key, "value": value})

        return memory, evidence_mem_id

    def _generate_distractor_kv(self, idx: int) -> Tuple[str, str]:
        """Generate plausible but irrelevant KV pair."""
        templates = [
            (f"employee_{idx}_name", f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"),
            (f"project_{idx}_budget", f"${self.rng.randint(10, 500) * 1000}"),
            (f"dept_{idx}_headcount", str(self.rng.randint(5, 50))),
            (f"product_{idx}_sku", f"SKU-{self.rng.randint(1000, 9999)}"),
            (f"vendor_{idx}_contact", f"{self.rng.choice(FIRST_NAMES).lower()}@{self.rng.choice(COMPANIES).lower().replace(' ', '')}.com"),
        ]
        return self.rng.choice(templates)

    def format_context(self, docs: List[Dict], memory: List[Dict],
                      tools: List[str], query: str) -> str:
        """Format the full context string."""
        parts = []

        # Documents section
        parts.append("=== DOCUMENTS ===")
        for doc in docs:
            parts.append(f"[{doc['id']}] {doc['content']}")

        # Memory section
        parts.append("\n=== MEMORY ===")
        for mem in memory:
            parts.append(f"[{mem['id']}] {mem['key']}: {mem['value']}")

        # Tools section
        parts.append("\n=== AVAILABLE TOOLS ===")
        for tool_name in tools:
            tool_info = TOOLS[tool_name]
            parts.append(f"- {tool_name}: {tool_info['description']}")

        # Query section
        parts.append(f"\n=== QUERY ===\n{query}")

        return "\n".join(parts)

    # Skill-specific generators
    def generate_arithmetic(self, difficulty: int) -> Example:
        """Generate arithmetic skill example."""
        # Create arithmetic problem
        if difficulty == 1:
            a, b = self.rng.randint(10, 99), self.rng.randint(10, 99)
            op = self.rng.choice(['+', '-', '*'])
        elif difficulty == 2:
            a, b = self.rng.randint(100, 999), self.rng.randint(10, 99)
            op = self.rng.choice(['+', '-', '*', '/'])
        else:
            a, b = self.rng.randint(100, 999), self.rng.randint(100, 999)
            op = self.rng.choice(['*', '/'])

        if op == '+':
            result = a + b
        elif op == '-':
            result = a - b
        elif op == '*':
            result = a * b
        else:
            result = round(a / b, 2)

        # Person and context
        person = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        company = self.rng.choice(COMPANIES)

        # Evidence document content
        evidence_doc_content = f"Financial report: {person} at {company} processed {a} units in Q1."
        evidence_key = f"{person.replace(' ', '_').lower()}_q2_units"
        evidence_value = str(b)

        # Configure context size
        n_docs = self.rng.randint(50, 200)
        n_memory = self.rng.randint(64, 512)

        # Position evidence (for needle-in-haystack effect)
        evidence_position = self.rng.random()
        evidence_doc_idx = int(evidence_position * n_docs)
        evidence_mem_idx = int(evidence_position * n_memory)

        docs, doc_id = self.generate_documents(n_docs, evidence_doc_idx,
                                               evidence_doc_content, "financial")
        memory, mem_id = self.generate_memory(n_memory, evidence_mem_idx,
                                              evidence_key, evidence_value)

        tools_used = ["calculator"]
        query = f"What is the total units processed by {person} across Q1 and Q2? Use the calculator to compute the sum."

        if op == '+':
            expr = f"{a}+{b}"
        else:
            # Vary the operation based on query phrasing
            query = f"If {person} processed {a} units in Q1 and needed to {'multiply' if op == '*' else 'divide'} by {b} for the annual projection, what is the result?"
            expr = f"{a}{op}{b}"

        tool_trace = [{"tool": "calculator", "args": expr, "result": str(result)}]

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("arithmetic"),
            context=context,
            query=query,
            answer=str(result),
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=tool_trace,
            skill="arithmetic",
            evidence_position=evidence_position
        )

    def generate_string_transform(self, difficulty: int) -> Example:
        """Generate string transformation skill example."""
        operations = ["reverse", "upper", "lower", "capitalize"]
        op = self.rng.choice(operations)

        # Generate target string
        if difficulty == 1:
            target = self.rng.choice(FIRST_NAMES).lower()
        elif difficulty == 2:
            target = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}".lower()
        else:
            target = " ".join([self.rng.choice(FIRST_NAMES).lower() for _ in range(3)])

        # Compute result
        if op == "reverse":
            result = target[::-1]
        elif op == "upper":
            result = target.upper()
        elif op == "lower":
            result = target.lower()
        else:
            result = target.capitalize()

        # Context setup
        evidence_doc_content = f"Security code for vault access: the passphrase is '{target}'"
        evidence_key = "transform_operation"
        evidence_value = op

        n_docs = self.rng.randint(50, 150)
        n_memory = self.rng.randint(64, 256)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "security")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              evidence_key, evidence_value)

        tools_used = ["string_processor"]
        query = f"Find the vault passphrase and apply the required transformation from memory. What is the result?"

        tool_trace = [{"tool": "string_processor", "args": f"{op}, {target}", "result": result}]

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("string_transform"),
            context=context,
            query=query,
            answer=result,
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=tool_trace,
            skill="string_transform",
            evidence_position=evidence_position
        )

    def generate_logical_entailment(self, difficulty: int) -> Example:
        """Generate logical entailment skill example."""
        # Create logical statements
        person = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        dept = self.rng.choice(DEPARTMENTS)
        company = self.rng.choice(COMPANIES)

        # Premise types
        if difficulty == 1:
            premise1 = f"All {dept} employees at {company} have security clearance."
            premise2_key = f"{person.replace(' ', '_').lower()}_role"
            premise2_value = f"{dept} employee at {company}"
            query_stmt = f"Does {person} have security clearance?"
            answer = "Yes"
        elif difficulty == 2:
            premise1 = f"No {dept} employee at {company} works remotely."
            premise2_key = f"{person.replace(' ', '_').lower()}_dept"
            premise2_value = f"{dept} at {company}"
            query_stmt = f"Can {person} work remotely?"
            answer = "No"
        else:
            other_dept = self.rng.choice([d for d in DEPARTMENTS if d != dept])
            premise1 = f"If someone works in {dept} at {company}, they report to {other_dept}."
            premise2_key = f"{person.replace(' ', '_').lower()}_position"
            premise2_value = f"{dept} lead at {company}"
            query_stmt = f"Which department does {person} report to?"
            answer = other_dept

        evidence_doc_content = f"Policy document: {premise1}"

        n_docs = self.rng.randint(75, 200)
        n_memory = self.rng.randint(100, 400)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "policy")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              premise2_key, premise2_value)

        tools_used = []  # No tools needed for logical reasoning
        query = f"Based on company policy and employee records: {query_stmt}"

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("logical_entailment"),
            context=context,
            query=query,
            answer=answer,
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=[],
            skill="logical_entailment",
            evidence_position=evidence_position
        )

    def generate_table_join(self, difficulty: int) -> Example:
        """Generate table join skill example."""
        # Create join scenario
        person = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        project_id = f"PRJ-{self.rng.randint(100, 999)}"
        budget = self.rng.randint(50, 500) * 1000

        # Document has person -> project mapping
        evidence_doc_content = f"Assignment record: {person} is lead on project {project_id}."

        # Memory has project -> budget mapping
        evidence_key = f"project_{project_id}_budget"
        evidence_value = f"${budget:,}"

        n_docs = self.rng.randint(80, 180)
        n_memory = self.rng.randint(150, 512)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "assignments")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              evidence_key, evidence_value)

        tools_used = []
        query = f"What is the budget for the project that {person} leads?"

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("table_join"),
            context=context,
            query=query,
            answer=f"${budget:,}",
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=[],
            skill="table_join",
            evidence_position=evidence_position
        )

    def generate_date_arithmetic(self, difficulty: int) -> Example:
        """Generate date arithmetic skill example."""
        # Base date
        year = self.rng.randint(2020, 2025)
        month = self.rng.randint(1, 12)
        day = self.rng.randint(1, 28)
        base_date = datetime(year, month, day)

        # Offset
        if difficulty == 1:
            offset = self.rng.randint(1, 30)
        elif difficulty == 2:
            offset = self.rng.randint(30, 90)
        else:
            offset = self.rng.randint(90, 365)

        direction = self.rng.choice([1, -1])
        result_date = base_date + timedelta(days=offset * direction)

        person = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        event = self.rng.choice(["project deadline", "contract renewal", "review date", "milestone"])

        evidence_doc_content = f"Schedule: {person}'s {event} is set for {base_date.strftime('%Y-%m-%d')}."
        evidence_key = f"{person.replace(' ', '_').lower()}_date_adjustment"
        evidence_value = f"{'+' if direction > 0 else '-'}{offset} days"

        n_docs = self.rng.randint(60, 160)
        n_memory = self.rng.randint(80, 300)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "schedule")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              evidence_key, evidence_value)

        tools_used = ["date_calculator"]
        query = f"If {person}'s {event} needs to be adjusted according to the stored offset, what is the new date?"

        tool_trace = [{
            "tool": "date_calculator",
            "args": f"{base_date.strftime('%Y-%m-%d')}, {'+' if direction > 0 else ''}{offset * direction}",
            "result": result_date.strftime('%Y-%m-%d')
        }]

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("date_arithmetic"),
            context=context,
            query=query,
            answer=result_date.strftime('%Y-%m-%d'),
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=tool_trace,
            skill="date_arithmetic",
            evidence_position=evidence_position
        )

    def generate_pattern_matching(self, difficulty: int) -> Example:
        """Generate pattern matching skill example."""
        # Create pattern scenario
        pattern_types = ["email", "phone", "code", "id"]
        ptype = self.rng.choice(pattern_types)

        if ptype == "email":
            name = self.rng.choice(FIRST_NAMES).lower()
            domain = self.rng.choice(COMPANIES).lower().replace(" ", "")
            target = f"{name}@{domain}.com"
            pattern_desc = "email addresses ending in .com"
        elif ptype == "phone":
            target = f"{self.rng.randint(100,999)}-{self.rng.randint(100,999)}-{self.rng.randint(1000,9999)}"
            pattern_desc = "phone numbers in XXX-XXX-XXXX format"
        elif ptype == "code":
            target = f"{''.join([chr(self.rng.randint(65,90)) for _ in range(3)])}-{self.rng.randint(100,999)}"
            pattern_desc = "codes in ABC-### format"
        else:
            target = f"ID{self.rng.randint(10000, 99999)}"
            pattern_desc = "IDs starting with 'ID' followed by 5 digits"

        person = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"

        evidence_doc_content = f"Contact record for {person}: primary contact is {target}"
        evidence_key = "required_pattern_type"
        evidence_value = pattern_desc

        n_docs = self.rng.randint(70, 180)
        n_memory = self.rng.randint(90, 350)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "contacts")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              evidence_key, evidence_value)

        tools_used = []
        query = f"Find the contact information for {person} that matches the required pattern type stored in memory."

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("pattern_matching"),
            context=context,
            query=query,
            answer=target,
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=[],
            skill="pattern_matching",
            evidence_position=evidence_position
        )

    def generate_unit_conversion(self, difficulty: int) -> Example:
        """Generate unit conversion skill example."""
        conversions = [
            ("km", "miles", 0.621371),
            ("kg", "pounds", 2.20462),
            ("celsius", "fahrenheit", None),  # Special formula
            ("meters", "feet", 3.28084),
            ("liters", "gallons", 0.264172),
        ]

        from_unit, to_unit, factor = self.rng.choice(conversions)

        if difficulty == 1:
            value = self.rng.randint(1, 100)
        elif difficulty == 2:
            value = self.rng.randint(100, 1000)
        else:
            value = round(self.rng.uniform(0.1, 100), 2)

        if factor is None:  # Celsius to Fahrenheit
            result = round(value * 9/5 + 32, 2)
        else:
            result = round(value * factor, 2)

        product = self.rng.choice(PRODUCTS)

        evidence_doc_content = f"Specification: The {product} weighs/measures {value} {from_unit}."
        evidence_key = "target_unit_system"
        evidence_value = to_unit

        n_docs = self.rng.randint(60, 150)
        n_memory = self.rng.randint(70, 280)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "specifications")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              evidence_key, evidence_value)

        tools_used = ["unit_converter"]
        query = f"Convert the {product}'s measurement to the target unit system specified in memory."

        tool_trace = [{
            "tool": "unit_converter",
            "args": f"{value}, {from_unit}, {to_unit}",
            "result": str(result)
        }]

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("unit_conversion"),
            context=context,
            query=query,
            answer=str(result),
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=tool_trace,
            skill="unit_conversion",
            evidence_position=evidence_position
        )

    def generate_comparison(self, difficulty: int) -> Example:
        """Generate comparison skill example."""
        person1 = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        person2 = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        while person2 == person1:
            person2 = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"

        metric = self.rng.choice(["sales", "performance score", "project count", "tenure"])

        if difficulty == 1:
            val1, val2 = self.rng.randint(50, 100), self.rng.randint(50, 100)
        else:
            val1, val2 = self.rng.randint(100, 1000), self.rng.randint(100, 1000)

        evidence_doc_content = f"Performance data: {person1} achieved {metric} of {val1}."
        evidence_key = f"{person2.replace(' ', '_').lower()}_{metric.replace(' ', '_')}"
        evidence_value = str(val2)

        n_docs = self.rng.randint(80, 190)
        n_memory = self.rng.randint(100, 400)
        evidence_position = self.rng.random()

        docs, doc_id = self.generate_documents(n_docs, int(evidence_position * n_docs),
                                               evidence_doc_content, "performance")
        memory, mem_id = self.generate_memory(n_memory, int(evidence_position * n_memory),
                                              evidence_key, evidence_value)

        tools_used = ["calculator"]
        query = f"Who has higher {metric}, {person1} or {person2}? By how much?"

        diff = abs(val1 - val2)
        winner = person1 if val1 > val2 else person2
        answer = f"{winner} by {diff}"

        tool_trace = [{
            "tool": "calculator",
            "args": f"abs({val1}-{val2})",
            "result": str(diff)
        }]

        context = self.format_context(docs, memory, tools_used, query)

        return Example(
            id=self._make_id("comparison"),
            context=context,
            query=query,
            answer=answer,
            evidence_docs=[doc_id],
            evidence_memory=[mem_id],
            tool_trace=tool_trace,
            skill="comparison",
            evidence_position=evidence_position
        )

    def generate_example(self, skill: str, difficulty: int) -> Example:
        """Generate a single example for the given skill."""
        generators = {
            "arithmetic": self.generate_arithmetic,
            "string_transform": self.generate_string_transform,
            "logical_entailment": self.generate_logical_entailment,
            "table_join": self.generate_table_join,
            "date_arithmetic": self.generate_date_arithmetic,
            "pattern_matching": self.generate_pattern_matching,
            "unit_conversion": self.generate_unit_conversion,
            "comparison": self.generate_comparison,
        }
        return generators[skill](difficulty)

    def generate_dataset(self, n_examples: int, output_path: str,
                        context_length: int = 8192) -> None:
        """Generate full dataset with balanced skills and difficulties."""
        examples = []

        examples_per_skill = n_examples // len(SKILLS)
        remainder = n_examples % len(SKILLS)

        print(f"Generating {n_examples} examples across {len(SKILLS)} skills...")

        for skill_idx, skill in enumerate(SKILLS):
            n_for_skill = examples_per_skill + (1 if skill_idx < remainder else 0)
            print(f"  {skill}: {n_for_skill} examples")

            for i in range(n_for_skill):
                # Vary difficulty (1-3)
                difficulty = (i % 3) + 1

                # Set deterministic sub-seed for reproducibility
                self.rng.seed(self._hash_seed(self.seed, skill, i))

                example = self.generate_example(skill, difficulty)
                examples.append(example)

        # Shuffle deterministically
        self.rng.seed(self.seed)
        self.rng.shuffle(examples)

        # Write output
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            for ex in examples:
                record = {
                    "id": ex.id,
                    "context": ex.context,
                    "query": ex.query,
                    "answer": ex.answer,
                    "evidence_docs": ex.evidence_docs,
                    "evidence_memory": ex.evidence_memory,
                    "tool_trace": ex.tool_trace,
                    "skill": ex.skill,
                    "evidence_position": round(ex.evidence_position, 4)
                }
                f.write(json.dumps(record) + "\n")

        print(f"Written {len(examples)} examples to {output_path}")

        # Print statistics
        skill_counts = {}
        position_buckets = {"0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
        tool_usage = {"with_tools": 0, "no_tools": 0}

        for ex in examples:
            skill_counts[ex.skill] = skill_counts.get(ex.skill, 0) + 1

            pos = ex.evidence_position
            if pos < 0.2:
                position_buckets["0.0-0.2"] += 1
            elif pos < 0.4:
                position_buckets["0.2-0.4"] += 1
            elif pos < 0.6:
                position_buckets["0.4-0.6"] += 1
            elif pos < 0.8:
                position_buckets["0.6-0.8"] += 1
            else:
                position_buckets["0.8-1.0"] += 1

            if ex.tool_trace:
                tool_usage["with_tools"] += 1
            else:
                tool_usage["no_tools"] += 1

        print("\nDataset Statistics:")
        print(f"  Skills: {skill_counts}")
        print(f"  Evidence positions: {position_buckets}")
        print(f"  Tool usage: {tool_usage}")


def main():
    parser = argparse.ArgumentParser(description="Generate ROUTE-Bench evaluation data")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--n-examples", type=int, default=1000, help="Number of examples to generate")
    parser.add_argument("--output", type=str, default="data/routebench_eval.jsonl",
                       help="Output JSONL file path")
    parser.add_argument("--context-length", type=int, default=8192,
                       help="Target context length")

    args = parser.parse_args()

    generator = RouteBenchGenerator(seed=args.seed)
    generator.generate_dataset(
        n_examples=args.n_examples,
        output_path=args.output,
        context_length=args.context_length
    )


if __name__ == "__main__":
    main()
