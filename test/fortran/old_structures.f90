!$fo language(gnu) structures(dec)
! STRUCTURE, RECORD, UNION and MAP of DEC Fortran, which gfortran takes with -fdec-structure
module old_structures_m
  implicit none
  structure /point/
    integer x /3/
    integer k(2, 2) /1, 2, 3, 4/
    real w(3) /1, 2*2.5/
  end structure
  interface operator (.near.)
    module procedure is_near
  end interface
contains
  logical function is_near(a, b)
    type(point), intent(in) :: a, b
    is_near = abs(a.x - b.x) < 2.and.a.w(1).eq.b.w(1)
  end function is_near
end module old_structures_m

program old_structures
  use old_structures_m
  implicit none
  integer, parameter :: n = 2
  structure /word/
    integer(1) tag
    union
      map
        integer(4) whole
      end map
      map
        integer(2) low, high
      end map
      map
        character(1) byte(4)
        integer(8) long
      endmap
    end union
    character(2) %fill
    character*3 behind
  end structure
  structure /line/
    record /point/ from, to
    structure /mark/ marks(n)
      integer k(2, 2)
      union
        map
          real(8) a
        end map
        map
          union
            map
              integer(4) i
            end map
            map
              real(4) r
            end map
          end union
          integer(4) j
        end map
      end union
    end structure
  end structure
  record /word/ w, words(2)
  record /line/ line
  record /point/ point
  integer :: i
  w.whole = 65538                                    ! 1 0002 in base 65536
  w.behind = 'end'
  print *, w.low, w.high, ichar(w.byte(3)), w.behind
  w.high = 2
  print *, w.whole, loc(w.behind) - loc(w), sizeof(w), loc(w.long) - loc(w)
  words = w
  words(2).low = 7
  print *, words(1).whole, words(2).whole
  print *, line.from.x, line.from.k(1, 2), line.to.w
  line.marks(1).a = 1.5d0
  line.marks(2).i = 5
  line.marks(2).j = line.marks(2).i + 1
  print *, line.marks(1).i, line.marks(1).j, line.marks(2).i, line.marks(2).j
  do i = 1, 3
    line.marks(1).r = real(i)
    print *, line.marks(1).i.eq.transfer(real(i), i), line.marks(1).a > 1
  end do
  point.x = 4
  print *, point.near.line.from, sizeof(line)
  call use_types()
  call dotted()
contains
  subroutine dotted()                                ! members with the names of operators
    structure /inner/
      integer(4) b
      logical(4) l
    end structure
    structure /outer/
      record /inner/ and
      record /inner/ eq
      integer(4) or
    end structure
    record /outer/ o
    integer(4) :: b
    logical(4) :: l
    b = 1
    l = .false.
    o%and%b = 4
    o%and%l = .true.
    o%eq%b = 5
    o%eq%l = .false.
    print *, o .and. b, o .eq. b, o .and. l .and. l, o .eq. l .or. .true.
  end subroutine dotted
  subroutine use_types()                             ! the library for exp has a type of this name
    structure /pair/
      real first
    end structure
    record /pair/ a
    a.first = 0.0
    print *, exp(a.first)
  end subroutine use_types
end program old_structures
