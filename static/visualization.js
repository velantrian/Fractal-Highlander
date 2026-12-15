    function setTooltipContent(tooltip, label, title) {
        // Graph labels/summaries are memory data, not trusted HTML. Build the
        // tooltip with text nodes so stored content cannot execute as markup.
        tooltip.replaceChildren();
        const strong = document.createElement('strong');
        strong.textContent = label || '';
        tooltip.appendChild(strong);
        tooltip.appendChild(document.createElement('br'));
        tooltip.appendChild(document.createTextNode(title || ''));
    }

    function showError(message) {
        const paragraph = document.createElement('p');
        paragraph.style.padding = '20px';
        paragraph.style.color = '#fca5a5';
        paragraph.textContent = message;
        document.getElementById('graph').insertAdjacentElement('afterend', paragraph);
    }

    async function loadAndVisualize() {
        let token = sessionStorage.getItem('fractalApiToken') || '';
        if (!token) {
            token = window.prompt('Enter FRACTAL_API_TOKEN for this visualization tab') || '';
            if (token) sessionStorage.setItem('fractalApiToken', token);
        }
        if (!token) throw new Error('API token is required to load graph data');
        const response = await fetch('/visualization/graph_data.json', {
            headers: { 'Authorization': 'Bearer ' + token }
        });
        if (!response.ok) throw new Error(response.status === 401 ? 'Invalid API token' : 'Run: python main.py viz-export');
        const raw = await response.json();
        // Exported graph data is memory content, not a trusted shape: a
        // malformed or huge export must not crash d3 (missing edge endpoint
        // throws) or freeze the tab (unbounded force simulation).
        if (!raw || !Array.isArray(raw.nodes) || !Array.isArray(raw.edges)) {
            throw new Error('graph_data.json has no nodes/edges arrays; re-run: python main.py viz-export');
        }
        if (typeof d3 === 'undefined') throw new Error('D3 failed to load (CDN unreachable); graph not rendered');
        const MAX_NODES = 2000, MAX_EDGES = 5000;
        const seenIds = new Set(); const nodes = [];
        for (const n of raw.nodes) {
            if (nodes.length >= MAX_NODES) break;
            if (!n || (typeof n.id !== 'string' && typeof n.id !== 'number')) continue;
            const id = String(n.id);
            if (!id || seenIds.has(id)) continue;
            seenIds.add(id);
            const size = Number.isFinite(n.size) ? Math.min(30, Math.max(3, n.size)) : 8;
            const type = ['person', 'project', 'concept'].includes(String(n.type || '').toLowerCase())
                ? String(n.type).toLowerCase() : '';
            nodes.push({ id, size, type,
                label: typeof n.label === 'string' ? n.label.slice(0, 200) : id,
                title: typeof n.title === 'string' ? n.title.slice(0, 2000) : '' });
        }
        const edges = [];
        for (const e of raw.edges) {
            if (edges.length >= MAX_EDGES) break;
            if (!e) continue;
            const source = String(e.source), target = String(e.target);
            if (seenIds.has(source) && seenIds.has(target)) edges.push({ source, target });
        }
        const data = { nodes, edges };
        const truncated = raw.nodes.length > nodes.length || raw.edges.length > edges.length;
        document.getElementById('nodeCount').textContent = `Nodes: ${nodes.length}` + (truncated ? ` (of ${raw.nodes.length}, capped/filtered)` : '');
        document.getElementById('edgeCount').textContent = `Edges: ${edges.length}` + (truncated ? ` (of ${raw.edges.length})` : '');
        const svg = d3.select('#graph');
        const width = window.innerWidth;
        const height = window.innerHeight - 80;
        const simulation = d3.forceSimulation(data.nodes)
            .force('link', d3.forceLink(data.edges).id(d => d.id).distance(100))
            .force('charge', d3.forceManyBody().strength(-300))
            .force('center', d3.forceCenter(width / 2, height / 2))
            .force('collide', d3.forceCollide().radius(d => d.size + 10));
        const link = svg.selectAll('.link').data(data.edges).enter().append('line').attr('class','link').attr('stroke-width',2);
        const node = svg.selectAll('.node').data(data.nodes).enter().append('circle')
            .attr('class', d => `node ${(d.type || '').toLowerCase()}`).attr('r', d => d.size).call(drag(simulation));
        const labels = svg.selectAll('.label').data(data.nodes).enter().append('text').attr('class','label').text(d => d.label);
        simulation.on('tick', () => {
            link.attr('x1',d=>d.source.x).attr('y1',d=>d.source.y).attr('x2',d=>d.target.x).attr('y2',d=>d.target.y);
            node.attr('cx',d=>d.x=Math.max(d.size,Math.min(width-d.size,d.x))).attr('cy',d=>d.y=Math.max(d.size,Math.min(height-d.size,d.y)));
            labels.attr('x',d=>d.x).attr('y',d=>d.y+d.size+15);
        });
        const tooltip=document.getElementById('tooltip');
        node.on('mouseover',function(event,d){tooltip.style.display='block';setTooltipContent(tooltip,d.label,d.title);tooltip.style.left=(event.pageX+10)+'px';tooltip.style.top=(event.pageY+10)+'px';})
            .on('mousemove',event=>{tooltip.style.left=(event.pageX+10)+'px';tooltip.style.top=(event.pageY+10)+'px';})
            .on('mouseout',()=>{tooltip.style.display='none';});
    }
    function drag(simulation){
        return d3.drag()
            .on('start',(event,d)=>{if(!event.active)simulation.alphaTarget(.3).restart();d.fx=d.x;d.fy=d.y;})
            .on('drag',(event,d)=>{d.fx=event.x;d.fy=event.y;})
            .on('end',(event,d)=>{if(!event.active)simulation.alphaTarget(0);d.fx=null;d.fy=null;});
    }
    loadAndVisualize().catch(err => showError(err.message));
    