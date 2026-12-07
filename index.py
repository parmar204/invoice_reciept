import json
import sqlite3
from typing import Optional
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, model_validator

load_dotenv()


class LineItem(BaseModel):
    description: str = Field(..., description="Item or service description")
    quantity: float = Field(..., gt=0, description="Quantity purchased")
    unit_price: float = Field(..., ge=0, description="Unit price of the item or service")
    line_total: float = Field(..., ge=0, description="Total price for the line item")

    @model_validator(mode="after")
    def check_line_total(self) -> "LineItem":
        expected = round(self.quantity * self.unit_price, 2)
        if abs(self.line_total - expected) > 0.02:
            raise ValueError(
                f"Line item '{self.description}' total ({self.line_total}) "
                f"does not match quantity * unit_price ({expected})."
            )
        return self


class InvoiceRecord(BaseModel):
    vendor_name: str = Field(..., description="Merchant or vendor name")
    invoice_date: str = Field(..., description="Invoice or receipt date (YYYY-MM-DD if possible)")
    items: list[LineItem] = Field(..., min_length=1, description="Purchased line items")
    subtotal: float = Field(..., ge=0, description="Sum of line items before tax")
    tax_amount: float = Field(0.0, ge=0, description="Total tax charged")
    total_amount: float = Field(..., gt=0, description="Final total amount paid")

    @model_validator(mode="after")
    def check_total_amount(self) -> "InvoiceRecord":
        items_sum = round(sum(item.line_total for item in self.items), 2)
        if abs(self.subtotal - items_sum) > 0.02:
            raise ValueError(
                f"Subtotal ({self.subtotal}) does not match sum of line items ({items_sum})."
            )

        expected_total = round(self.subtotal + self.tax_amount, 2)
        if abs(self.total_amount - expected_total) > 0.02:
            raise ValueError(
                f"Total amount ({self.total_amount}) does not match "
                f"subtotal + tax ({expected_total})."
            )
        return self


llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")
structured_llm = llm.with_structured_output(InvoiceRecord)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You extract structured accounting data from messy plain-text invoices and receipts. "
        "Extract exact numbers from the text. If a tax amount is not listed, set tax_amount to 0.0.",
    ),
    ("human", "{raw_text}"),
])

extractor_chain = prompt | structured_llm


def init_db(db_path: str = "invoices.db"):
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS invoices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vendor_name TEXT NOT NULL,
            invoice_date TEXT NOT NULL,
            subtotal REAL NOT NULL,
            tax_amount REAL NOT NULL,
            total_amount REAL NOT NULL,
            items_json TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def save_invoice(conn: sqlite3.Connection, record: InvoiceRecord) -> int:
    cursor = conn.execute(
        """
        INSERT INTO invoices (vendor_name, invoice_date, subtotal, tax_amount, total_amount, items_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            record.vendor_name,
            record.invoice_date,
            record.subtotal,
            record.tax_amount,
            record.total_amount,
            json.dumps([item.model_dump() for item in record.items]),
        ),
    )
    conn.commit()
    return cursor.lastrowid


def process_receipt(raw_text: str, conn: sqlite3.Connection) -> Optional[InvoiceRecord]:
    try:
        record = extractor_chain.invoke({"raw_text": raw_text})
        row_id = save_invoice(conn, record)
        print(f"Saved valid invoice #{row_id} from {record.vendor_name} (Total: {record.total_amount})")
        return record
    except Exception as exc:
        print(f"Rejected invoice due to validation/extraction error: {exc}")
        return None


if __name__ == "__main__":
    db_conn = init_db()

    valid_receipt = """
    *** GREEN LEAF CAFE ***
    Date: 2026-12-05
    2x Oat Latte @ 4.50 = 9.00
    1x Avocado Toast @ 11.50 = 11.50
    Subtotal: 20.50
    Tax: 1.64
    TOTAL PAID: 22.14
    """

    bad_math_invoice = """
    Apex Office Supplies
    Inv Date: Dec 06, 2026
    3x Gel Pens @ 2.00 = 6.00
    1x Notebook @ 10.00 = 10.00
    Subtotal: 16.00
    Tax: 2.00
    Total: 25.00
    """

    process_receipt(valid_receipt, db_conn)
    process_receipt(bad_math_invoice, db_conn)
    db_conn.close()