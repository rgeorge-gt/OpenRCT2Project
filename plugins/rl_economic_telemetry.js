/*
 * Read-only finance/staff/maintenance exporter for OpenRCT2 0.5.6.
 * Does not change gameplay state. The only mutation is plugin sharedStorage.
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
    var lastMonth = null;
    var closed = {};
    for (var i = 0; i < TYPES.length; i++) closed[TYPES[i]] = 0;

    function capture() {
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
        var rides = {};
        for (var r = 0; r < map.rides.length; r++) {
            var ride = map.rides[r];
            if (ride) rides[String(ride.id)] = {
                inspection_interval: ride.inspectionInterval,
                reliability: ride.reliability,
                downtime: ride.downtime,
                status: ride.status
            };
        }
        return {schema: 1, ticks: date.ticksElapsed, month: month,
                current: current, cumulative: totals, staff: staff, rides: rides,
                entrance_fee_allowed: !park.getFlag('freeParkEntry') && !park.getFlag('noMoney')};
    }

    function publish() {
        try {
            var result = capture();
            if (result) context.sharedStorage.set(KEY, result);
        } catch (e) {
            context.sharedStorage.set(KEY, {schema: 1, error: String(e), ticks: date.ticksElapsed});
        }
    }
    registerPlugin({
        name: 'RL Economic Telemetry (read only)', version: '1.0.0',
        authors: ['DSAN6650 project'], type: 'local', licence: 'MIT',
        targetApiVersion: 124,
        main: function () {
            publish();
            context.subscribe('interval.tick', function () {
                if (context.mode === 'normal' && date.ticksElapsed % 32 === 0) publish();
            });
        }
    });
})();
