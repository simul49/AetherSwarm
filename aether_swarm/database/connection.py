"""
MySQL Database Connection Manager
==================================
Connection pool management, database initialization, and query execution
for persistent mission logging, node state, and spatial memory archival.

Uses PyMySQL for synchronous, thread-safe MySQL access.
"""

import os
import time
import logging
import threading
from typing import Optional, Dict, Any, List, Tuple
from contextlib import contextmanager

logger = logging.getLogger(__name__)

try:
    import pymysql
    from pymysql.cursors import DictCursor
    PYMYSQL_AVAILABLE = True
except ImportError:
    PYMYSQL_AVAILABLE = False
    logger.warning("pymysql not installed. Database features disabled. "
                   "Install with: pip install pymysql")

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class DatabaseManager:
    """
    Thread-safe MySQL connection pool manager.
    
    Features:
    - Connection pooling with auto-reconnect
    - Thread-local connections for safe concurrent access
    - Automatic database and table creation
    - Query logging and performance tracking
    """
    
    MAX_POOL_SIZE = 10
    CONNECTION_TIMEOUT_S = 10
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        self.host = host or os.getenv("DB_HOST", "127.0.0.1")
        self.port = port or int(os.getenv("DB_PORT", "3306"))
        self.user = user or os.getenv("DB_USER", "root")
        self.password = password or os.getenv("DB_PASSWORD", "")
        self.database = database or os.getenv("DB_NAME", "AetherSwarm")
        
        self._connected = False
        self._pool: List[pymysql.Connection] = [] if PYMYSQL_AVAILABLE else []
        self._pool_lock = threading.Lock()
        self._local = threading.local()
        
        # Statistics
        self._total_queries = 0
        self._total_errors = 0
        self._total_query_time_ms = 0.0
    
    @property
    def is_available(self) -> bool:
        """Check if database is available."""
        return PYMYSQL_AVAILABLE and self._connected
    
    # ========================================================================
    # Connection Management
    # ========================================================================
    
    def connect(self) -> bool:
        """Establish database connection and create database if needed."""
        if not PYMYSQL_AVAILABLE:
            logger.warning("[DB] pymysql not installed - database features disabled")
            return False
        
        try:
            # First connect without database to create it if needed
            conn = pymysql.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                charset='utf8mb4',
                connect_timeout=self.CONNECTION_TIMEOUT_S,
            )
            
            with conn.cursor() as cursor:
                cursor.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{self.database}` "
                    f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            conn.close()
            
            # Now connect to the actual database
            test_conn = self._create_connection()
            if test_conn:
                test_conn.close()
                self._connected = True
                logger.info(f"[DB] Connected to MySQL: {self.host}:{self.port}/{self.database}")
                
                # Create tables
                from .models import create_tables
                create_tables(self)
                
                return True
            
        except Exception as e:
            logger.error(f"[DB] Connection failed: {e}")
            self._connected = False
        
        return False
    
    def _create_connection(self) -> Optional[pymysql.Connection]:
        """Create a new MySQL connection."""
        try:
            return pymysql.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.database,
                charset='utf8mb4',
                connect_timeout=self.CONNECTION_TIMEOUT_S,
                cursorclass=DictCursor,
                autocommit=True,
            )
        except Exception as e:
            logger.error(f"[DB] Failed to create connection: {e}")
            return None
    
    def _get_connection(self) -> Optional[pymysql.Connection]:
        """Get a connection from the pool or create a new one."""
        if not PYMYSQL_AVAILABLE:
            return None
        
        # Try thread-local first
        conn = getattr(self._local, 'connection', None)
        if conn and conn.open:
            return conn
        
        # Get from pool
        with self._pool_lock:
            while self._pool:
                conn = self._pool.pop()
                try:
                    conn.ping(reconnect=True)
                    self._local.connection = conn
                    return conn
                except Exception:
                    pass  # Stale connection, discard
        
        # Create new connection
        conn = self._create_connection()
        if conn:
            self._local.connection = conn
        
        return conn
    
    def _return_connection(self, conn: pymysql.Connection):
        """Return a connection to the pool."""
        if not conn or not conn.open:
            return
        
        with self._pool_lock:
            if len(self._pool) < self.MAX_POOL_SIZE:
                self._pool.append(conn)
                self._local.connection = None
            else:
                try:
                    conn.close()
                except Exception:
                    pass
    
    @contextmanager
    def cursor(self):
        """Context manager for database operations."""
        conn = self._get_connection()
        if conn is None:
            yield None
            return
        
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception as e:
            conn.rollback()
            self._total_errors += 1
            logger.error(f"[DB] Query error: {e}")
            raise
        finally:
            cursor.close()
            self._return_connection(conn)
    
    # ========================================================================
    # Query Execution
    # ========================================================================
    
    def execute(self, sql: str, params: tuple = None) -> Optional[int]:
        """
        Execute a write query and return last row ID.
        
        Args:
            sql: SQL query with %s placeholders
            params: Query parameters
        
        Returns:
            Last insert ID, or None on failure.
        """
        start = time.time()
        
        try:
            with self.cursor() as cursor:
                if cursor is None:
                    return None
                cursor.execute(sql, params)
                self._total_queries += 1
                self._total_query_time_ms += (time.time() - start) * 1000
                return cursor.lastrowid
        except Exception as e:
            self._total_errors += 1
            return None
    
    def execute_many(self, sql: str, params_list: List[tuple]) -> int:
        """
        Execute a batch write query.
        
        Returns:
            Number of affected rows.
        """
        start = time.time()
        
        try:
            with self.cursor() as cursor:
                if cursor is None:
                    return 0
                count = cursor.executemany(sql, params_list)
                self._total_queries += 1
                self._total_query_time_ms += (time.time() - start) * 1000
                return count
        except Exception:
            return 0
    
    def fetch_one(self, sql: str, params: tuple = None) -> Optional[Dict]:
        """Execute a read query and return one row."""
        start = time.time()
        
        try:
            with self.cursor() as cursor:
                if cursor is None:
                    return None
                cursor.execute(sql, params)
                self._total_queries += 1
                self._total_query_time_ms += (time.time() - start) * 1000
                return cursor.fetchone()
        except Exception:
            return None
    
    def fetch_all(self, sql: str, params: tuple = None) -> List[Dict]:
        """Execute a read query and return all rows."""
        start = time.time()
        
        try:
            with self.cursor() as cursor:
                if cursor is None:
                    return []
                cursor.execute(sql, params)
                self._total_queries += 1
                self._total_query_time_ms += (time.time() - start) * 1000
                return cursor.fetchall()
        except Exception:
            return []
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_stats(self) -> dict:
        """Get database statistics."""
        return {
            "connected": self._connected,
            "host": f"{self.host}:{self.port}",
            "database": self.database,
            "pool_size": len(self._pool),
            "total_queries": self._total_queries,
            "total_errors": self._total_errors,
            "avg_query_ms": round(
                self._total_query_time_ms / max(self._total_queries, 1), 2
            ),
        }
    
    def close(self):
        """Close all connections in the pool."""
        with self._pool_lock:
            for conn in self._pool:
                try:
                    conn.close()
                except Exception:
                    pass
            self._pool.clear()
        
        conn = getattr(self._local, 'connection', None)
        if conn:
            try:
                conn.close()
            except Exception:
                pass
            self._local.connection = None
        
        self._connected = False
        logger.info("[DB] All connections closed")


# ============================================================================
# Singleton Access
# ============================================================================

_global_db: Optional[DatabaseManager] = None
_db_lock = threading.Lock()


def get_db_manager() -> DatabaseManager:
    """Get or create the global database manager singleton."""
    global _global_db
    with _db_lock:
        if _global_db is None:
            _global_db = DatabaseManager()
            _global_db.connect()
        return _global_db
