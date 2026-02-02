import asyncio
import asyncpg
from data_pipeline.db_manager import DBManager
from data_pipeline.config import Config
from loguru import logger
from dotenv import load_dotenv
import os

async def create_database_if_not_exists():
    sys_db_dsn = f"postgresql://{Config.DB_USER}:{Config.DB_PASSWORD}@{Config.DB_HOST}:{Config.DB_PORT}/postgres"
    target_db = Config.DB_NAME

    try:
        # Connect to system database 'postgres' to check/create target DB
        conn = await asyncpg.connect(sys_db_dsn)
        
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", target_db)
        if not exists:
            logger.info(f"Database '{target_db}' does not exist. Creating...")
            await conn.execute(f'CREATE DATABASE "{target_db}"')
            logger.info(f"Database '{target_db}' created successfully.")
        else:
            logger.info(f"Database '{target_db}' already exists.")
            
        await conn.close()
    except Exception as e:
        logger.error(f"Failed to check/create database: {e}")
        # Note: If 'postgres' db doesn't exist or connection fails, this will block.
        # But usually 'postgres' exists.

async def main():
    # Load environment variables
    load_dotenv()
    
    # Check if DB vars are set
    if not os.getenv("DB_NAME"):
        logger.error("Error: DB_NAME not found in environment variables.")
        logger.error("Please ensure you have a .env file with DB configuration.")
        return

    # Ensure DB exists
    await create_database_if_not_exists()

    logger.info(f"Connecting to database '{os.getenv('DB_NAME')}' at {os.getenv('DB_HOST')}...")
    
    db = DBManager()
    
    try:
        await db.connect()
        logger.info("Connection successful. Initializing schema...")
        
        await db.init_schema()
        logger.info("Schema initialization complete.")
        logger.info("Created tables: 'tokens', 'ohlcv' (Hypertable if TimescaleDB is available).")
        
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    finally:
        await db.close()
        logger.info("Connection closed.")

if __name__ == "__main__":
    asyncio.run(main())
