!$fo language(gnu) texts(numbers)
integer i, k, a/5/, b(3)/1,2*7/
integer(8) j8
real r
real(8) d
complex(8) z
logical l
character(6) c
integer, static :: st
automatic :: au
parameter q = 3, w = 4.5
data k/4habcd/, r/4hwxyz/
print *, a, b, q, w
print '(a4,1x,a4)', k, r
i = 4h1234
j8 = 'ab'
d = 8habcdefgh
z = 16habcdefghijklmnop
c = 3hxyz
print '(a4,1x,a8,1x,a8,1x,2a8,1x,a,1x,a4)', i, j8, d, z, c
if (i == 4h1234) print *, 'equal'
assign 10 to i
goto i
print *, 'no'
10 print *, 'ten'
assign 20 to k
goto k, (10, 20)
print *, 'no'
20 assign 30 to k
write (*, k) 5
30 format ('five ', i3)
assign 40 to k
print k, 6
40 format ('six ', i3)
call c1()
end
subroutine c1()
integer :: t(4) = [1,2,3,4]
integer x, y(2,*), n
pointer (p, x), (q, y)
real v(2)
pointer (qq, v)
target t
p = loc(t(2))
print *, x
p = p + 4
x = 30
q = loc(t)
print *, t, y(2,2)
q = q + 4
y(1,1) = 9
print *, t
end
