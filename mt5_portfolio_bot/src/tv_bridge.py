# tv_bridge.py - Python connector to control TradingView Desktop from python bots
import json
import time
import requests
import websocket

class TradingViewBridge:
    def __init__(self, host="localhost", port=9222):
        self.host = host
        self.port = port
        self.ws_url = None
        self.ws = None
        self.api_path = "window.TradingViewApi._activeChartWidgetWV.value()"
        self._connected = False
        
    def connect(self):
        """Establish connection to TradingView DevTools port."""
        if self._connected and self.ws:
            try:
                # Test connection
                self.evaluate("1")
                return True
            except:
                self.close()
                
        try:
            # Query active DevTools targets
            resp = requests.get(f"http://{self.host}:{self.port}/json", timeout=1.5)
            if resp.status_code != 200:
                return False
                
            targets = resp.json()
            chart_target = None
            
            # Find target with TradingView chart
            for t in targets:
                url = t.get("url", "")
                if t.get("type") == "page" and "tradingview.com/chart" in url:
                    chart_target = t
                    break
            
            # Fallback to any tradingview page
            if not chart_target:
                for t in targets:
                    url = t.get("url", "")
                    if t.get("type") == "page" and "tradingview" in url:
                        chart_target = t
                        break
                        
            if not chart_target:
                return False
                
            self.ws_url = chart_target["webSocketDebuggerUrl"]
            if "localhost" in self.ws_url:
                self.ws_url = self.ws_url.replace("localhost", "127.0.0.1")
            self.ws = websocket.create_connection(self.ws_url, timeout=2.0)
            
            # Enable runtime execution in DevTools
            self.send_cdp("Runtime.enable")
            self._connected = True
            return True
        except Exception as e:
            # Silent failure/warning to protect bot runtime
            print(f"[TV Bridge] Connection error: {e}")
            self._connected = False
            return False
            
    def close(self):
        """Close the WebSocket connection."""
        if self.ws:
            try:
                self.ws.close()
            except:
                pass
            self.ws = None
        self._connected = False
        
    def send_cdp(self, method, params=None):
        """Send a Chrome DevTools Protocol command."""
        if params is None:
            params = {}
        req_id = int(time.time() * 1000) % 1000000
        payload = {
            "id": req_id,
            "method": method,
            "params": params
        }
        try:
            self.ws.send(json.dumps(payload))
            while True:
                res_str = self.ws.recv()
                res = json.loads(res_str)
                if "id" in res and res["id"] == req_id:
                    return res
        except Exception as e:
            self.close()
            return None
            
    def evaluate(self, expression):
        """Evaluate javascript on the active TradingView tab and return the value."""
        if not self._connected or not self.ws:
            if not self.connect():
                return None
                
        res = self.send_cdp("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True
        })
        
        if res and "result" in res and "result" in res["result"]:
            result = res["result"]["result"]
            if "value" in result:
                return result["value"]
            elif "description" in result:
                print(f"[TV Bridge] JS execution error: {result['description']}")
        return None

    # --- TradingView Controls ---
    
    def get_state(self):
        """Get current chart symbol, resolution, type, and indicators."""
        js = f"""
        (function() {{
            var chart = {self.api_path};
            if (!chart) return null;
            var studies = [];
            try {{
                var allStudies = chart.getAllStudies();
                studies = allStudies.map(function(s) {{
                    return {{ id: s.id, name: s.name || s.title || 'unknown' }};
                }});
            }} catch(e) {{}}
            return {{
                symbol: chart.symbol(),
                resolution: chart.resolution(),
                chartType: chart.chartType(),
                studies: studies
            }};
        }})()
        """
        return self.evaluate(js)
        
    def set_symbol(self, symbol):
        """Change chart symbol (e.g. OANDA:XAUUSD)."""
        js = f"""
        (function() {{
            var chart = {self.api_path};
            if (!chart) return false;
            chart.setSymbol("{symbol}", {{}});
            return true;
        }})()
        """
        return self.evaluate(js)
        
    def set_timeframe(self, timeframe):
        """Change chart timeframe resolution (e.g. 1, 5, 15, 60, D)."""
        js = f"""
        (function() {{
            var chart = {self.api_path};
            if (!chart) return false;
            chart.setResolution("{timeframe}", {{}});
            return true;
        }})()
        """
        return self.evaluate(js)
        
    def clear_drawings(self):
        """Remove all drawings and shapes on the chart."""
        js = f"""
        (function() {{
            var chart = {self.api_path};
            if (!chart) return false;
            chart.removeAllShapes();
            return true;
        }})()
        """
        return self.evaluate(js)
        
    def draw_horizontal_line(self, price, label="Line", color="#ff0000", width=2):
        """Draw a horizontal line at a specific price."""
        timestamp = int(time.time())
        js = f"""
        (function() {{
            var chart = {self.api_path};
            if (!chart) return null;
            chart.createShape(
                {{ time: {timestamp}, price: {price} }},
                {{
                    shape: "horizontal_line",
                    overrides: {{
                        linecolor: "{color}",
                        linewidth: {width},
                        showLabel: true,
                        textcolor: "{color}",
                        fontsize: 12
                    }},
                    text: "{label}"
                }}
            );
            return true;
        }})()
        """
        return self.evaluate(js)
        
    def draw_trade_setup(self, entry_price, sl_price, tp_price, symbol=None, timeframe=None):
        """Draw an entry line, SL line, and TP line. Optionally changes symbol and timeframe first."""
        if symbol:
            self.set_symbol(symbol)
            time.sleep(0.5)
        if timeframe:
            self.set_timeframe(timeframe)
            time.sleep(0.5)
            
        # Clear previous drawings first to avoid cluttering
        self.clear_drawings()
        time.sleep(0.1)
        
        # Draw setup lines
        self.draw_horizontal_line(entry_price, f"🟢 ENTRY @ {entry_price}", color="#00E676", width=2)
        self.draw_horizontal_line(sl_price, f"🛑 SL @ {sl_price}", color="#FF5252", width=2)
        self.draw_horizontal_line(tp_price, f"🎯 TP @ {tp_price}", color="#29B6F6", width=2)
        
        print(f"[TV Bridge] Sent trade setup to TradingView: Entry={entry_price}, SL={sl_price}, TP={tp_price}")
        return True

    def draw_prediction_label(self, buy_prob, sell_prob, text_msg=""):
        """Draw a text label on the chart showing AI JST Predictions."""
        import datetime
        timestamp = int(time.time())
        # We need a price point for the text. We will fetch the current close price.
        state = self.get_state()
        if not state:
            return False
            
        js_get_price = f"{self.api_path}.symbolExt().last_price || 0"
        price = self.evaluate(js_get_price)
        if not price or price == 0:
            # Fallback
            price = 4083.0
            
        msg = f"🔮 AI JST Prediction: BUY {buy_prob:.1f}% | SELL {sell_prob:.1f}%"
        if text_msg:
            msg += f" \\n {text_msg}"
            
        js = f"""
        (function() {{
            var chart = {self.api_path};
            if (!chart) return null;
            chart.createShape(
                {{ time: {timestamp}, price: {price} }},
                {{
                    shape: "text",
                    overrides: {{
                        color: "#E0E0E0",
                        fontsize: 14,
                        bold: true,
                        drawBackground: true,
                        backgroundColor: "#1A237E",
                        backgroundTransparency: 30,
                        borderWidth: 2,
                        borderColor: "#3F51B5"
                    }},
                    text: "{msg}"
                }}
            );
            return true;
        }})()
        """
        return self.evaluate(js)
