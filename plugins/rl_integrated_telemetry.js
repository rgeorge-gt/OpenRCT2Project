/*
 * Read-only finance/staff/maintenance exporter for OpenRCT2 0.5.6.
 * Does not change gameplay state. Publishes sharedStorage and serves local read-only ride records.
 * The file plugin.store.json is read by the local Python integration.
 * See docs/ECONOMIC_BENCHMARK.md for installation and verification.
 */
(function () {
    var KEY = 'openrct2.rl_economic_telemetry.v1';
    var TYPES = [
        'ride_construction', 'ride_runningcosts', 'land_purchase', 'landscaping',
        'park_entrance_tickets', 'park_ride_tickets', 'shop_sales', 'shop_stock',
        'food_drink_sales', 'food_drink_stock', 'wages', 'marketing', 'research', 'interest'
    ];
    // Separate local-only reader for small ride records. It cannot execute actions.
    // Session is transport identity, not part of game state or reward.
    var readerPort = 20142;
    var readerSession = String(Date.now()) + '-' + String(Math.random()).slice(2);
    var reader = null;
    function coords(c) {
        return c ? {x:c.x,y:c.y,z:c.z,direction:c.direction} : null;
    }
    function compactRide(ride) {
        var stations = [], nativeStations = ride.stations;
        for (var i=0; i<nativeStations.length; i++) {
            var st=nativeStations[i];
            stations.push({entrance:coords(st && st.entrance),exit:coords(st && st.exit)});
        }
        return {id:ride.id, name:ride.name, type:ride.type,
            classification:ride.classification, status:ride.status,
            price:ride.price, totalCustomers:ride.totalCustomers, totalProfit:ride.totalProfit,
            stations:stations, inspection_interval:ride.inspectionInterval,
            reliability:ride.reliability,downtime:ride.downtime};
    }
    function startReader() {
        reader=network.createListener();
        reader.on('connection',function(socket) {
            var buffer='', handled=false;
            socket.setNoDelay(true);
            socket.on('error',function() {});
            socket.on('data',function(chunk) {
                if (handled) return;
                buffer+=chunk;
                if (buffer.length>2048) { handled=true; socket.end(); return; }
                var end=buffer.indexOf('\n');
                if (end<0) return;
                handled=true;
                var request=null, response;
                try {
                    request=JSON.parse(buffer.slice(0,end));
                    if (!request || request.session!==readerSession ||
                        typeof request.id!=='number' || request.id<0 || request.id%1!==0 ||
                        context.mode!=='normal') throw new Error('Invalid read request');
                    var row=null, rides=map.rides;
                    for(var i=0;i<rides.length;i++) {
                        if(rides[i] && rides[i].id===request.id) { row=compactRide(rides[i]); break; }
                    }
                    response={ok:true,session:readerSession,id:request.id,ride:row};
                } catch(e) {
                    response={ok:false,session:readerSession,id:request && request.id,error:String(e)};
                }
                // ASCII on the wire; avoid split UTF-8 code points in clients.
                var encoded=JSON.stringify(response).replace(/[^\x00-\x7f]/g,function(c) {
                    return '\\u'+('0000'+c.charCodeAt(0).toString(16)).slice(-4);
                });
                socket.write(encoded+'\n');
            });
        });
        reader.listen(readerPort,'127.0.0.1');
    }
    var lastMonth = null;
    var closed = {};
    for (var i = 0; i < TYPES.length; i++) closed[TYPES[i]] = 0;

    function capture(includeGuests) {
        if (context.mode !== 'normal') return;
        var month = date.monthsElapsed;
        if (lastMonth !== null && month < lastMonth) {
            // A different save was loaded without restarting the process.
            for (var reset = 0; reset < TYPES.length; reset++) closed[TYPES[reset]] = 0;
            lastMonth = null;
        }
        if (lastMonth === null) lastMonth = month;
        var current = {};
        var totals = {};
        for (var n = 0; n < TYPES.length; n++) {
            var key = TYPES[n];
            var values = park.getMonthlyExpenditure(key);
            if (!values || typeof values[0] !== 'number' || !isFinite(values[0])) {
                throw new Error('Invalid monthly expenditure for ' + key);
            }
            if (month > lastMonth) {
                // Closed last month is in history[1] at month rollover.
                // For a skipped month the history would be insufficient: fail closed.
                if (month !== lastMonth + 1 || typeof values[1] !== 'number') {
                    throw new Error('Skipped or unavailable monthly history');
                }
                closed[key] += values[1];
            }
            current[key] = values[0];
            totals[key] = closed[key] + current[key];
        }
        lastMonth = month;
        var people = map.getAllEntities('staff');
        var staff = [];
        for (var s = 0; s < people.length; s++) {
            staff.push({id: people[s].id, staff_type: people[s].staffType,
                        orders: people[s].orders});
        }
        var rides = {}, nativeRides=map.rides;
        for (var r = 0; r < nativeRides.length; r++) {
            var ride = nativeRides[r];
            if (ride) rides[String(ride.id)] = compactRide(ride);
        }
        var guestSummary = null;
        if (includeGuests) {
            var guests = map.getAllEntities('guest'), nGuest = 0, total = 0, unhappy = 0;
            for (var g=0; g<guests.length; g++) {
                if (guests[g].isInPark && typeof guests[g].happiness === 'number') {
                    nGuest++; total += guests[g].happiness; if (guests[g].happiness <= 128) unhappy++;
                }
            }
            guestSummary = {sample_size:nGuest, mean_happiness:nGuest ? total/nGuest : null,
                unhappy_fraction:nGuest ? unhappy/nGuest : null, all_entity_count:guests.length};
        }
        return {schema: 1, ride_reader:{protocol:1,port:readerPort,session:readerSession}, guest_summary:guestSummary, ticks: date.ticksElapsed, month: month,
                current: current, cumulative: totals, staff: staff, rides: rides,
                entrance_fee_allowed: !park.getFlag('freeParkEntry') && !park.getFlag('noMoney')};
    }

    var lastTick = null, lastHadGuests = false;
    function publish(includeGuests) {
        try {
            var result = capture(includeGuests);
            if (result) { context.sharedStorage.set(KEY, result); lastTick=result.ticks; lastHadGuests=includeGuests; }
        } catch (e) {
            context.sharedStorage.set(KEY, {schema: 1, error: String(e), ticks: date.ticksElapsed});
        }
    }
    registerPlugin({
        name: 'RL Economic Telemetry (read only)', version: '2.0.1',
        authors: ['DSAN6650 project'], type: 'local', licence: 'MIT',
        targetApiVersion: 124,
        main: function () {
            try { startReader(); }
            catch(e) {
                context.sharedStorage.set(KEY,{schema:1,error:'Compact ride reader: '+String(e),ticks:date.ticksElapsed});
                return;
            }
            publish(false);
            context.subscribe('interval.tick', function () {
                if (context.mode === 'normal' && date.monthsElapsed !== lastMonth) publish(false);
            });
            // Paused snapshots, including exact native clock, without scanning guests at each game tick.
            context.setInterval(function () {
                if (context.mode === 'normal' && context.paused && (lastTick !== date.ticksElapsed || !lastHadGuests)) publish(true);
            }, 100);
        }
    });
})();
