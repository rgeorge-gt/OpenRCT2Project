// Offline smoke of the plugin's wire format, not a live OpenRCT2 test.
const assert=require('assert');
const fs=require('fs');
const vm=require('vm');
const path=require('path');
let plugin, stored, onConnection;
const fakeRide={id:0,name:'Café ride',type:1,classification:'ride',status:'open',price:[15,0],
    totalCustomers:3,totalProfit:25,stations:[{entrance:{x:32,y:64,z:0,direction:1},exit:null}],
    inspectionInterval:2,reliability:80,downtime:0};
const sandbox={
    registerPlugin:p=>plugin=p,
    map:{rides:[fakeRide],getAllEntities:()=>[]},
    date:{ticksElapsed:29752,monthsElapsed:1},
    park:{getMonthlyExpenditure:()=>[0,0],getFlag:()=>false},
    context:{mode:'normal',paused:true,sharedStorage:{set:(k,v)=>stored=v},subscribe:()=>{},setInterval:()=>{}},
    network:{createListener:()=>({on:(event,fn)=>{assert.equal(event,'connection');onConnection=fn;},
        listen:(port,host)=>{assert.equal(port,20142);assert.equal(host,'127.0.0.1');}})}
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../plugins/rl_integrated_telemetry.js'),'utf8'),sandbox);
plugin.main();
assert.equal(stored.rides['0'].name,'Café ride');
assert.equal(stored.ride_reader.port,20142);
function request(id,session=stored.ride_reader.session) {
    let receive, wire='';
    onConnection({setNoDelay:()=>{},on:(name,fn)=>{if(name==='data') receive=fn;},write:line=>wire+=line,end:()=>{}});
    const req=JSON.stringify({session,id})+'\n';
    receive(req.slice(0,5)); assert.equal(wire,''); receive(req.slice(5));
    assert.ok(wire.endsWith('\n')); assert.ok(/^[\x00-\x7f]*$/.test(wire));
    return JSON.parse(wire);
}
assert.equal(request(0).ride.name,'Café ride');
fakeRide.price[0]=20; assert.equal(request(0).ride.price[0],20);
sandbox.map.rides=[]; assert.equal(request(0).ride,null);
assert.equal(request(0,'wrong-session').ok,false);
console.log('Compact ride plugin mock passed (read-only wire, live change, absence, session check)');
