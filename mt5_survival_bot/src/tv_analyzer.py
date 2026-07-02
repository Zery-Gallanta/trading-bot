# tv_analyzer.py - Analyzes TradingView chart indicators and drawings
import os
import sys
import time
from typing import Dict, Any

# Ensure we can import from core/utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from tv_bridge import TradingViewBridge

class TradingViewAnalyzer:
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the TradingView Analyzer.
        
        Args:
            config: Bot configuration dictionary.
        """
        self.config = config
        self.bridge = TradingViewBridge()
        
        # Configuration parameters
        trading_cfg = config.get('trading', {})
        self.symbol = trading_cfg.get('symbol', 'OANDA:XAUUSD')
        self.timeframe = trading_cfg.get('timeframe', '15')
        
        # Failsafe behavior (strict = WAIT if connection fails)
        self.failsafe_strict = True 

    def get_ict_labels(self):
        """Fetch all Pine labels drawn by the ICT Concepts indicator."""
        js = """
        (function() {
            var chart = window.TradingViewApi._activeChartWidgetWV.value()._chartWidget;
            var model = chart.model();
            var sources = model.model().dataSources();
            for (var si = 0; si < sources.length; si++) {
                var s = sources[si];
                if (!s.metaInfo) continue;
                try {
                    var meta = s.metaInfo();
                    var name = meta.description || meta.shortDescription || '';
                    if (!name || (name.indexOf("ICT") === -1 && name.indexOf("Smart") === -1)) continue;
                    
                    var g = s._graphics;
                    if (!g || !g._primitivesCollection) continue;
                    var pc = g._primitivesCollection;
                    var items = [];
                    var outer = pc.dwglabels;
                    if (outer) {
                        var inner = outer.get('labels');
                        if (inner) {
                            var coll = inner.get(false);
                            if (coll && coll._primitivesDataById && coll._primitivesDataById.size > 0) {
                                coll._primitivesDataById.forEach(function(v, id) { 
                                    items.push({
                                        id: id, 
                                        text: v.t || '', 
                                        price: v.y != null ? Math.round(v.y * 100) / 100 : null, 
                                        x: v.x, 
                                        yloc: v.yl
                                    }); 
                                });
                            }
                        }
                    }
                    if (items.length > 0) {
                        return items;
                    }
                } catch(e) {}
            }
            return [];
        })()
        """
        return self.bridge.evaluate(js)

    def get_bb_values(self):
        """Fetch Bollinger Bands Basis, Upper, and Lower values."""
        js = """
        (function() {
            var chart = window.TradingViewApi._activeChartWidgetWV.value()._chartWidget;
            var model = chart.model();
            var sources = model.model().dataSources();
            for (var si = 0; si < sources.length; si++) {
                var s = sources[si];
                if (!s.metaInfo) continue;
                try {
                    var meta = s.metaInfo();
                    var name = meta.description || meta.shortDescription || '';
                    if (!name || name.indexOf("Bollinger Bands") === -1) continue;
                    
                    var values = {};
                    var dwv = s.dataWindowView();
                    if (dwv) {
                        var items = dwv.items();
                        if (items) {
                            for (var i = 0; i < items.length; i++) {
                                var item = items[i];
                                if (item._value && item._value !== '∅' && item._title) {
                                    values[item._title] = parseFloat(item._value.replace(/[^0-9.\\-]/g, ''));
                                }
                            }
                        }
                    }
                    if (Object.keys(values).length > 0) {
                        return values;
                    }
                } catch(e) {}
            }
            return null;
        })()
        """
        return self.bridge.evaluate(js)

    def get_last_price(self) -> float:
        """Fetch the current close price from the chart."""
        js = """
        (function() {
            var chart = window.TradingViewApi._activeChartWidgetWV.value();
            if (!chart) return 0;
            try {
                var bars = chart._chartWidget.model().mainSeries().bars();
                if (bars && typeof bars.lastIndex === 'function') {
                    var last = bars.valueAt(bars.lastIndex());
                    if (last && last[4] != null) return last[4];
                }
            } catch(e) {}
            try {
                var ext = chart.symbolExt();
                if (ext && ext.last_price != null) return ext.last_price;
                if (ext && ext.last != null) return ext.last;
            } catch(e) {}
            return 0;
        })()
        """
        price = self.bridge.evaluate(js)
        return float(price) if price else 0.0

    def get_market_bias(self) -> Dict[str, Any]:
        """
        Evaluates the TradingView chart state to determine the current bias.
        
        Returns:
            Dictionary with 'bias' (BUY, SELL, WAIT) and details.
        """
        # 1. Connect to TradingView Desktop
        if not self.bridge.connect():
            if self.failsafe_strict:
                return {
                    "bias": "WAIT",
                    "reason": "TradingView Desktop not connected (Failsafe Strict)",
                    "bb": None,
                    "latest_signal": None
                }
            else:
                return {
                    "bias": "WAIT",
                    "reason": "TradingView Desktop not connected",
                    "bb": None,
                    "latest_signal": None
                }

        try:
            # 2. Get last price
            price = self.get_last_price()
            if price == 0.0:
                return {"bias": "WAIT", "reason": "Unable to read last price from chart", "bb": None, "latest_signal": None}
                
            # 3. Get Bollinger Bands values
            bb = self.get_bb_values()
            if not bb or "Basis" not in bb or "Upper" not in bb or "Lower" not in bb:
                return {"bias": "WAIT", "reason": "Bollinger Bands values not found on chart", "bb": None, "latest_signal": None}
                
            basis = bb["Basis"]
            upper = bb["Upper"]
            lower = bb["Lower"]
            
            # 4. Get ICT labels
            labels = self.get_ict_labels()
            if not labels:
                return {"bias": "WAIT", "reason": "No ICT Concepts labels found on chart", "bb": bb, "latest_signal": None}
                
            # Filter for relevant structural labels: MSS, BOS, +OB, -OB
            valid_labels = []
            for l in labels:
                txt = l.get("text", "").upper()
                if any(x in txt for x in ["MSS", "BOS", "+OB", "-OB", "OB"]):
                    valid_labels.append(l)
                    
            if not valid_labels:
                return {"bias": "WAIT", "reason": "No structural ICT labels (BOS, MSS, OB) found", "bb": bb, "latest_signal": None}
                
            # Sort by bar index 'x' descending to get the latest signal
            valid_labels.sort(key=lambda l: l.get("x", 0), reverse=True)
            latest = valid_labels[0]
            
            latest_text = latest.get("text", "")
            latest_price = latest.get("price", 0.0)
            
            # 5. Determine bias from latest structural signal
            signal_bias = "WAIT"
            
            if "+OB" in latest_text or "OB" in latest_text and latest_text.startswith("+"):
                signal_bias = "BUY"
            elif "-OB" in latest_text or "OB" in latest_text and latest_text.startswith("-"):
                signal_bias = "SELL"
            elif "BOS" in latest_text or "MSS" in latest_text:
                # If breakout/shift is below current price, it is a bullish shift
                if latest_price < price:
                    signal_bias = "BUY"
                # If breakout/shift is above, it is a bearish shift
                elif latest_price > price:
                    signal_bias = "SELL"
                    
            # 6. Apply Bollinger Bands discount/premium filter
            final_bias = "WAIT"
            reason = ""
            
            if signal_bias == "BUY":
                # For BUY: Price must be in discount zone (below Bollinger Basis/middle band)
                if price <= basis:
                    final_bias = "BUY"
                    reason = f"Latest ICT structure is Bullish ({latest_text} @ {latest_price}) and price ({price:.2f}) is in discount zone (<= BB Basis {basis:.2f})"
                else:
                    reason = f"ICT is Bullish ({latest_text} @ {latest_price}) but price ({price:.2f}) is in premium zone (> BB Basis {basis:.2f}). Waiting for pullback."
            elif signal_bias == "SELL":
                # For SELL: Price must be in premium zone (above Bollinger Basis/middle band)
                if price >= basis:
                    final_bias = "SELL"
                    reason = f"Latest ICT structure is Bearish ({latest_text} @ {latest_price}) and price ({price:.2f}) is in premium zone (>= BB Basis {basis:.2f})"
                else:
                    reason = f"ICT is Bearish ({latest_text} @ {latest_price}) but price ({price:.2f}) is in discount zone (< BB Basis {basis:.2f}). Waiting for rebound."
            else:
                reason = f"Latest ICT signal ({latest_text} @ {latest_price}) is neutral/wait"
                
            return {
                "bias": final_bias,
                "reason": reason,
                "bb": bb,
                "latest_signal": latest
            }
            
        except Exception as e:
            return {
                "bias": "WAIT",
                "reason": f"Exception in TradingView Analyzer: {e}",
                "bb": None,
                "latest_signal": None
            }
        finally:
            self.bridge.close()
