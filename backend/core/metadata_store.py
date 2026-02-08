from typing import List, Dict, Optional
from datetime import datetime, date
from sqlalchemy.orm import Session
from sqlalchemy import and_
from core.database import Document, SessionLocal
import uuid

class MetadataStore:
    def __init__(self):
        print("📋 MetadataStore initialized (PostgreSQL)")
    
    def add_document(
        self,
        content: str,
        valid_from: str,
        valid_to: str,
        source: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> str:
        """
        Add a document with temporal metadata
        
        Args:
            content: Document text
            valid_from: Start date (YYYY-MM-DD)
            valid_to: End date (YYYY-MM-DD)
            source: Source filename/reference
            metadata: Additional metadata
            
        Returns:
            doc_id: Generated document ID
        """
        db = SessionLocal()
        try:
            # Convert string dates to date objects
            valid_from_date = datetime.strptime(valid_from, "%Y-%m-%d").date()
            valid_to_date = datetime.strptime(valid_to, "%Y-%m-%d").date()
            
            # Create document
            doc = Document(
                doc_id=uuid.uuid4(),
                content=content,
                valid_from=valid_from_date,
                valid_to=valid_to_date,
                source=source or "unknown",
                metadata=metadata or {}
            )
            
            db.add(doc)
            db.commit()
            db.refresh(doc)
            
            doc_id = str(doc.doc_id)
            print(f"✅ Added document to PostgreSQL: {doc_id[:8]}...")
            return doc_id
        
        except Exception as e:
            db.rollback()
            print(f"❌ Error adding document: {e}")
            raise
        finally:
            db.close()
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """Get document by ID"""
        db = SessionLocal()
        try:
            doc = db.query(Document).filter(Document.doc_id == uuid.UUID(doc_id)).first()
            if doc:
                return self._doc_to_dict(doc)
            return None
        finally:
            db.close()
    
    def get_all_documents(self) -> List[Dict]:
        """Get all documents"""
        db = SessionLocal()
        try:
            docs = db.query(Document).all()
            return [self._doc_to_dict(doc) for doc in docs]
        finally:
            db.close()
    
    def get_valid_documents(self, query_date: str) -> List[Dict]:
        """
        Get documents valid on a specific date
        
        Args:
            query_date: Date to check (YYYY-MM-DD)
            
        Returns:
            List of valid documents
        """
        db = SessionLocal()
        try:
            # Convert string to date
            query_date_obj = datetime.strptime(query_date, "%Y-%m-%d").date()
            
            # Query with date range
            docs = db.query(Document).filter(
                and_(
                    Document.valid_from <= query_date_obj,
                    Document.valid_to >= query_date_obj
                )
            ).all()
            
            result = [self._doc_to_dict(doc) for doc in docs]
            print(f"✅ Found {len(result)} valid documents for date: {query_date}")
            return result
        finally:
            db.close()
    
    def filter_by_ids(self, doc_ids: List[str]) -> List[Dict]:
        """Get documents by list of IDs"""
        db = SessionLocal()
        try:
            # Convert string IDs to UUIDs
            uuid_ids = [uuid.UUID(doc_id) for doc_id in doc_ids]
            
            docs = db.query(Document).filter(Document.doc_id.in_(uuid_ids)).all()
            return [self._doc_to_dict(doc) for doc in docs]
        finally:
            db.close()
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document"""
        db = SessionLocal()
        try:
            doc = db.query(Document).filter(Document.doc_id == uuid.UUID(doc_id)).first()
            if doc:
                db.delete(doc)
                db.commit()
                print(f"🗑️ Deleted document: {doc_id[:8]}...")
                return True
            return False
        except Exception as e:
            db.rollback()
            print(f"❌ Error deleting document: {e}")
            return False
        finally:
            db.close()
    
    def save(self):
        """Save metadata (no-op for PostgreSQL, auto-commits)"""
        pass
    
    def load(self):
        """Load metadata (no-op for PostgreSQL, reads from DB)"""
        pass
    
    def get_stats(self) -> dict:
        """Get metadata statistics"""
        db = SessionLocal()
        try:
            total_docs = db.query(Document).count()
            sources = db.query(Document.source).distinct().all()
            source_list = [s[0] for s in sources if s[0]]
            
            return {
                "total_documents": total_docs,
                "sources": source_list
            }
        finally:
            db.close()
    
    def _doc_to_dict(self, doc: Document) -> Dict:
        """Convert SQLAlchemy model to dict"""
        return {
            "doc_id": str(doc.doc_id),
            "content": doc.content,
            "valid_from": doc.valid_from.strftime("%Y-%m-%d"),
            "valid_to": doc.valid_to.strftime("%Y-%m-%d"),
            "source": doc.source,
            "created_at": doc.created_at.isoformat(),
            "metadata": doc.metadata or {}
        }

# Singleton instance
_metadata_store = None

def get_metadata_store() -> MetadataStore:
    """Get or create metadata store singleton"""
    global _metadata_store
    if _metadata_store is None:
        _metadata_store = MetadataStore()
    return _metadata_store