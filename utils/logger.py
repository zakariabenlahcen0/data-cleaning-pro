import pandas as pd
import datetime
import time
import json
import io

class AuditLogger:
    def __init__(self):
        self.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logs = []
        
    def log_event(self, action: str, method: str, params: dict, 
                  input_shape: tuple, output_shape: tuple, 
                  exec_time: float, memory_usage: float,
                  status: str = "Success", error_msg: str = None):
        """
        Log a single data processing event.
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        log_entry = {
            "timestamp": timestamp,
            "session_id": self.session_id,
            "action": action,
            "method": method,
            "params": json.dumps(params, default=str),  # Ensure serializable
            "input_rows": input_shape[0],
            "input_cols": input_shape[1],
            "output_rows": output_shape[0],
            "output_cols": output_shape[1],
            "rows_changed": input_shape[0] - output_shape[0],
            "cols_changed": input_shape[1] - output_shape[1],
            "exec_time_sec": round(exec_time, 4),
            "memory_mb": round(memory_usage / (1024 * 1024), 2),
            "status": status,
            "error_details": error_msg if error_msg else ""
        }
        
        self.logs.append(log_entry)
        
    def get_logs_raw(self) -> list:
        """Return raw logs list."""
        return self.logs

        
    def get_logs_df(self) -> pd.DataFrame:
        """Return logs as a pandas DataFrame for display."""
        if not self.logs:
            return pd.DataFrame(columns=["timestamp", "action", "method", "status", "exec_time_sec"])
        return pd.DataFrame(self.logs)
    
    def export_logs(self, format: str = "csv") -> bytes:
        """Export logs to bytes for download."""
        df = self.get_logs_df()
        
        if format == "csv":
            return df.to_csv(index=False).encode('utf-8')
        elif format == "json":
            return df.to_json(orient="records", indent=2).encode('utf-8')
        else:
            raise ValueError("Unsupported format. Use 'csv' or 'json'.")

    def get_summary_stats(self) -> dict:
        """Return summary statistics of the session."""
        if not self.logs:
            return {}
            
        df = pd.DataFrame(self.logs)
        stats = {
            "total_actions": len(df),
            "total_time": df['exec_time_sec'].sum(),
            "avg_time": df['exec_time_sec'].mean(),
            "errors": len(df[df['status'] == "Error"]),
            "rows_removed": df['rows_changed'].sum() if 'rows_changed' in df.columns else 0
        }
        return stats
