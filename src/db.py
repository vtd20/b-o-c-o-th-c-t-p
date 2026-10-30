
import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Đọc file .env tại thư mục gốc EDA_Sales_2025
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)

# Tạo URL kết nối PostgreSQL
db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.environ["PGUSER"],
    password=os.environ["PGPASSWORD"],
    host=os.environ["PGHOST"],
    port=int(os.environ["PGPORT"]),
    database=os.environ["PGDATABASE"]
)

# Tạo engine kết nối
engine = create_engine(db_url, pool_pre_ping=True)

def q(sql: str, **params) -> pd.DataFrame:
    """Chạy câu SQL và trả về DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql(
            text(sql),
            conn,
            params=params
        )

if __name__ == "__main__":
    print(q("SELECT COUNT(*) AS n FROM masked_data.invoice"))
